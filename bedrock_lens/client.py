from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Iterator

import boto3
from botocore.exceptions import (
    ClientError,
    EndpointConnectionError,
    NoCredentialsError,
    NoRegionError,
    PartialCredentialsError,
    ProfileNotFound,
    SSOError,
    TokenRetrievalError,
)
from rich.console import Console

from .cloudwatch import DEFAULT_LOG_GROUP

console = Console()

# Error codes AWS returns when the credentials exist but can't be used.
EXPIRED_CODES = {
    "ExpiredToken",
    "ExpiredTokenException",
    "RequestExpired",
    "InvalidClientTokenId",
    "UnrecognizedClientException",
    "InvalidSignatureException",
    "SignatureDoesNotMatch",
    "MissingAuthenticationTokenException",
}


def _no_region(out: Console | None = None) -> None:
    (out or console).print(
        "[red]No AWS region configured.[/red] "
        "Pass [bold]--region[/bold] or set [bold]AWS_DEFAULT_REGION[/bold]."
    )
    sys.exit(1)


def make_session(region: str | None, profile: str | None,
                 out: Console | None = None, require_region: bool = True) -> boto3.Session:
    """Create a boto3 Session, exiting with a readable error if the profile or region is missing.

    Pass `out` to print the error somewhere else than stdout (stderr for --output csv/json).
    With require_region=False a session without a region is allowed (--all-regions).
    """
    try:
        session = boto3.Session(profile_name=profile, region_name=region)
    except ProfileNotFound as exc:
        (out or console).print(f"[red]AWS profile not found:[/red] {exc}")
        sys.exit(1)
    if require_region and not session.region_name:
        _no_region(out)
    return session


def make_service_client(session: boto3.Session, service: str, out: Console | None = None):
    """Create a client for `service`, exiting with a readable error if the region is unusable."""
    try:
        return session.client(service)
    except NoRegionError:
        _no_region(out)


def make_client(region: str | None, profile: str | None):
    """Create a CloudWatch Logs client (kept for backwards compatibility)."""
    return make_service_client(make_session(region, profile), "logs")


def make_bedrock_client(region: str | None, profile: str | None):
    """Create an Amazon Bedrock client (kept for backwards compatibility)."""
    return make_service_client(make_session(region, profile), "bedrock")


@contextmanager
def friendly_aws_errors(out: Console | None = None) -> Iterator[None]:
    """Turn credential and connectivity failures into one readable line instead of a traceback.

    Credentials are resolved lazily by boto3, so these errors surface on the
    first API call, not when the session is created. Pass `out` to print the
    messages somewhere else than stdout (stderr for --output csv/json).
    """
    con = out or console
    try:
        yield
    except (NoCredentialsError, PartialCredentialsError):
        con.print(
            "[red]No usable AWS credentials found.[/red] "
            "Run [bold]aws configure[/bold] (or [bold]aws sso login[/bold]), "
            "or pass [bold]--profile[/bold]."
        )
        sys.exit(1)
    except (TokenRetrievalError, SSOError) as exc:
        con.print(f"[red]AWS SSO session problem:[/red] {exc}")
        con.print("[dim]Run [bold]aws sso login[/bold] and try again.[/dim]")
        sys.exit(1)
    except EndpointConnectionError as exc:
        con.print(f"[red]Could not reach AWS:[/red] {exc}")
        con.print("[dim]Check your network connection and the --region value.[/dim]")
        sys.exit(1)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in EXPIRED_CODES:
            con.print(f"[red]Your AWS credentials were rejected ({code}).[/red]")
            con.print("[dim]They may have expired: refresh them and try again.[/dim]")
            sys.exit(1)
        raise


def handle_client_error(exc: ClientError, log_group: str = DEFAULT_LOG_GROUP,
                        out: Console | None = None) -> None:
    """Print a human-readable message for a CloudWatch ClientError."""
    con = out or console
    code = exc.response["Error"]["Code"]
    msg  = exc.response["Error"]["Message"]
    if code == "ResourceNotFoundException":
        print_log_group_missing(log_group, con)
    elif code in ("AccessDeniedException", "UnauthorizedException"):
        con.print(f"[red]Access denied:[/red] {msg}")
        con.print(
            "[dim]Your credentials need [bold]logs:FilterLogEvents[/bold] "
            f"on [bold]{log_group}[/bold].[/dim]"
        )
    else:
        con.print(f"[red]AWS error ({code}):[/red] {msg}")


def print_log_group_missing(log_group: str, out: Console | None = None) -> None:
    con = out or console
    con.print(f"[yellow]Log group not found:[/yellow] {log_group}")
    con.print(
        "[dim]Run [bold]bedrock-lens --setup[/bold] to enable Bedrock model invocation "
        "logging, or pass [bold]--log-group[/bold] if yours has another name.[/dim]"
    )
