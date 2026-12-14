"""Checks that Bedrock model invocation logging can actually deliver logs.

Logging can look enabled while delivering nothing: if the IAM role in the
config was deleted, Bedrock silently drops every log event. These checks find
that and other gaps so the user isn't left staring at an empty table.
"""

from __future__ import annotations

from botocore.exceptions import ClientError

from .cloudwatch import log_group_from_config


def read_logging_config(bedrock_client) -> dict | None:
    """Return the region's loggingConfig ({} if logging is off), or None if it can't be read."""
    try:
        resp = bedrock_client.get_model_invocation_logging_configuration()
    except ClientError as exc:
        from .client import EXPIRED_CODES  # late import: client imports cloudwatch
        if exc.response.get("Error", {}).get("Code") in EXPIRED_CODES:
            raise  # let friendly_aws_errors explain it
        return None
    return resp.get("loggingConfig") or {}


def role_name_from_arn(role_arn: str) -> str:
    """'arn:aws:iam::123:role/path/Name' → 'Name'."""
    return role_arn.rsplit("/", 1)[-1]


def role_exists(iam_client, role_arn: str) -> bool | None:
    """True/False if the role exists, None if we aren't allowed to check."""
    try:
        iam_client.get_role(RoleName=role_name_from_arn(role_arn))
        return True
    except ClientError as exc:
        if exc.response["Error"]["Code"] == "NoSuchEntity":
            return False
        return None


def diagnose(config: dict | None, iam_client=None, region: str = "") -> list[str]:
    """Return human-readable problems with the logging setup (empty list if none found)."""
    where = f" in {region}" if region else ""
    if config is None:
        return []  # no permission to read it; nothing reliable to say
    if not log_group_from_config(config):
        return [
            f"Model invocation logging to CloudWatch is not enabled{where}. "
            "Run [bold]bedrock-lens --setup[/bold] to turn it on."
        ]

    problems: list[str] = []
    role_arn = (config.get("cloudWatchConfig") or {}).get("roleArn")
    if role_arn and iam_client is not None and role_exists(iam_client, role_arn) is False:
        problems.append(
            f"The logging role [bold]{role_name_from_arn(role_arn)}[/bold] no longer exists, "
            "so Bedrock is dropping every invocation log. "
            "Run [bold]bedrock-lens --setup[/bold] to repair it."
        )
    if not config.get("textDataDeliveryEnabled"):
        problems.append(
            "Text data delivery is off (textDataDeliveryEnabled), so text model calls may be missing. "
            "Run [bold]bedrock-lens --setup[/bold] to turn it on."
        )
    if not config.get("embeddingDataDeliveryEnabled"):
        problems.append(
            "Embedding data delivery is off (embeddingDataDeliveryEnabled), so embedding calls may be missing. "
            "Run [bold]bedrock-lens --setup[/bold] to include them."
        )
    return problems


# Probes in --all-regions must not hang on an unreachable region: short timeouts, one retry.
PROBE_CONFIG = {"connect_timeout": 2, "read_timeout": 10,
                "retries": {"mode": "standard", "total_max_attempts": 2}}


def logging_regions(session, max_workers: int = 16) -> tuple[list[str], dict[str, str]]:
    """Regions where Bedrock model invocation logging delivers to CloudWatch, for --all-regions.

    Probes every region the session knows Bedrock in, concurrently, and returns
    (regions with CloudWatch logging, {region: error} for regions that could not
    be checked, such as access denied or a read timeout). Regions whose endpoint
    cannot be reached at all (not enabled for the account) are skipped quietly.

    Rejected credentials (ExpiredToken, UnrecognizedClientException, ...) and
    missing ones are raised, for friendly_aws_errors to explain, unless the same
    credentials worked in another region: then the region is one the account has
    not enabled (opt-in regions answer UnrecognizedClientException) and is
    skipped quietly.
    """
    from concurrent.futures import ThreadPoolExecutor

    from botocore.config import Config
    from botocore.exceptions import (
        BotoCoreError, ConnectTimeoutError, EndpointConnectionError, NoCredentialsError,
        PartialCredentialsError, SSOError, TokenRetrievalError,
    )

    from .client import EXPIRED_CODES  # late import: client imports cloudwatch

    credential_errors = (NoCredentialsError, PartialCredentialsError, TokenRetrievalError, SSOError)
    regions = session.get_available_regions("bedrock")
    config = Config(**PROBE_CONFIG)
    # boto3 sessions are not thread-safe: create the clients first, call them in threads.
    clients = [session.client("bedrock", region_name=region, config=config) for region in regions]

    def probe(client) -> tuple[str, object]:
        try:
            resp = client.get_model_invocation_logging_configuration()
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in EXPIRED_CODES:
                return "credentials", exc
            if code in ("AccessDeniedException", "AccessDenied", "UnauthorizedException"):
                return "error", ("access denied (needs "
                                 "bedrock:GetModelInvocationLoggingConfiguration)")
            return "error", code or "ClientError"
        except credential_errors as exc:
            return "credentials", exc
        except (EndpointConnectionError, ConnectTimeoutError):
            # The regional endpoint can't be reached: a region this account has
            # not enabled or that is closed to it. Nothing can be logged there.
            return "unreachable", None
        except BotoCoreError as exc:  # read timeouts and other transport errors
            return "error", type(exc).__name__
        return "ok", bool(log_group_from_config(resp.get("loggingConfig")))

    if not clients:
        return [], {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(clients))) as pool:
        results = list(pool.map(probe, clients))

    if not any(kind == "ok" for kind, _ in results):
        for kind, value in results:
            if kind == "credentials":
                raise value
    found = [r for r, (kind, value) in zip(regions, results) if kind == "ok" and value]
    errors = {r: value for r, (kind, value) in zip(regions, results) if kind == "error"}
    return found, errors
