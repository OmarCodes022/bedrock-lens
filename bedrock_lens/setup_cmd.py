"""One-time setup: turn on (or repair) Bedrock model invocation logging to CloudWatch.

Bedrock keeps a single logging configuration per region, and
put_model_invocation_logging_configuration replaces all of it. Setup therefore
starts from the existing configuration and only changes the CloudWatch part
and the data delivery flags it needs, so an S3 destination or video logging
the user already set up is kept.
"""

from __future__ import annotations

import copy
import json
import time

import click
from botocore.exceptions import ClientError
from rich.console import Console
from rich.panel import Panel

from .client import EXPIRED_CODES, make_service_client
from .cloudwatch import DEFAULT_LOG_GROUP, log_group_from_config
from .health import read_logging_config, role_exists, role_name_from_arn

console = Console()

LOG_GROUP = DEFAULT_LOG_GROUP  # backwards compatibility
ROLE_NAME = "AmazonBedrockModelInvocationLoggingRole"
POLICY_NAME = "BedrockCloudWatchLogsPolicy"

# How long to keep retrying while a new IAM role propagates to Bedrock.
_ROLE_PROPAGATION_TIMEOUT = 60


def trust_policy(account_id: str) -> dict:
    """Only Bedrock, acting for this account, may assume the role (confused deputy guard)."""
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "bedrock.amazonaws.com"},
                "Action": "sts:AssumeRole",
                "Condition": {"StringEquals": {"aws:SourceAccount": account_id}},
            }
        ],
    }


def log_group_arn(account_id: str, log_group: str) -> str:
    return f"arn:aws:logs:*:{account_id}:log-group:{log_group}:*"


def permission_policy(resources: list[str]) -> dict:
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": ["logs:CreateLogStream", "logs:PutLogEvents"],
                "Resource": sorted(set(resources)),
            }
        ],
    }


def merged_logging_config(existing: dict | None, log_group: str, role_arn: str) -> dict:
    """Return the config to write: the existing one with CloudWatch delivery to
    `log_group` through `role_arn`, and text + embedding data delivery on.
    Everything else (S3 config, image/video flags, large data settings) is kept.
    """
    config = copy.deepcopy(existing or {})
    cw = dict(config.get("cloudWatchConfig") or {})
    cw["logGroupName"] = log_group
    cw["roleArn"] = role_arn
    config["cloudWatchConfig"] = cw
    config["textDataDeliveryEnabled"] = True
    config["embeddingDataDeliveryEnabled"] = True
    config.setdefault("imageDataDeliveryEnabled", False)
    return config


def _err(exc: ClientError) -> str:
    return exc.response["Error"]["Message"]


def run_setup(session, retention: int | None = None, log_group: str | None = None,
              assume_yes: bool = False) -> bool:
    """Run the setup wizard. Returns True when logging ends up healthy."""
    region  = session.region_name
    bedrock = make_service_client(session, "bedrock")
    logs    = make_service_client(session, "logs")
    iam     = make_service_client(session, "iam")
    sts     = make_service_client(session, "sts")

    try:
        account_id = sts.get_caller_identity()["Account"]
    except ClientError as exc:
        if exc.response["Error"]["Code"] in EXPIRED_CODES:
            raise
        console.print(f"[red]Cannot determine your AWS account:[/red] {_err(exc)}")
        return False

    console.print(Panel.fit(
        f"[bold]Bedrock Lens: logging setup[/bold]\n"
        f"Account: [cyan]{account_id}[/cyan]   Region: [cyan]{region}[/cyan]",
        border_style="blue",
    ))

    existing = read_logging_config(bedrock)
    if existing is None:
        console.print(
            "[yellow]Could not read the current logging configuration "
            "(bedrock:GetModelInvocationLoggingConfiguration).[/yellow]\n"
            "Setup needs it so it doesn't overwrite your settings. Grant that permission and re-run."
        )
        return False

    current_group = log_group_from_config(existing)
    target_group  = log_group or current_group or DEFAULT_LOG_GROUP
    current_role  = (existing.get("cloudWatchConfig") or {}).get("roleArn")

    # ── What needs to change ────────────────────────────────────────────────
    todo: list[str] = []
    role_ok = bool(current_role) and role_exists(iam, current_role) is not False
    if not current_group:
        todo.append(f"turn on logging to CloudWatch log group [cyan]{target_group}[/cyan]")
    elif current_group != target_group:
        todo.append(f"switch logging from [cyan]{current_group}[/cyan] to [cyan]{target_group}[/cyan]")
    if current_group and not role_ok:
        missing = role_name_from_arn(current_role or "") or "(none)"
        action = (f"recreate the missing role [cyan]{ROLE_NAME}[/cyan]" if missing == ROLE_NAME
                  else f"replace the missing role [cyan]{missing}[/cyan] with [cyan]{ROLE_NAME}[/cyan]")
        todo.append(f"{action} (Bedrock is dropping logs until then)")
    if current_group and not existing.get("textDataDeliveryEnabled"):
        todo.append("turn on text data delivery")
    if current_group and not existing.get("embeddingDataDeliveryEnabled"):
        todo.append("turn on embedding data delivery so embedding calls are counted")

    if not todo:
        console.print(
            "\n[green]✓[/green] Model invocation logging is already set up.\n"
            f"  Log group : [cyan]{current_group}[/cyan]\n"
            f"  Role      : [cyan]{current_role or 'n/a'}[/cyan]"
        )
        _apply_retention(logs, current_group, retention)
        return True

    console.print("\nSetup will:")
    for item in todo:
        console.print(f"  • {item}")
    kept = [k for k in ("s3Config", "videoDataDeliveryEnabled", "imageDataDeliveryEnabled")
            if k in existing]
    if kept:
        console.print(f"  [dim]Your other settings are kept: {', '.join(kept)}.[/dim]")
    if not assume_yes and not click.confirm("\nContinue?", default=True):
        console.print("[dim]Nothing changed.[/dim]")
        return False

    # ── 1. Log group ────────────────────────────────────────────────────────
    console.print(f"\n  [dim]1/3[/dim] Log group [cyan]{target_group}[/cyan] ...", end=" ")
    try:
        logs.create_log_group(logGroupName=target_group)
        console.print("[green]created[/green]")
    except ClientError as exc:
        if exc.response["Error"]["Code"] == "ResourceAlreadyExistsException":
            console.print("[dim]already exists[/dim]")
        else:
            console.print(f"[red]failed[/red]: {_err(exc)}")
            return False

    # ── 2. Role (reuse the configured one if it still exists) ───────────────
    # A working role that already writes to this log group needs no IAM changes,
    # so flipping a delivery flag never requires IAM write access.
    reuse = role_ok and bool(current_role) and (
        current_group == target_group or role_name_from_arn(current_role) != ROLE_NAME
    )
    if reuse:
        role_arn = current_role
        console.print(f"  [dim]2/3[/dim] Using existing role [cyan]{role_name_from_arn(role_arn)}[/cyan]")
        if current_group != target_group:
            console.print(
                f"  [yellow]Make sure that role may write to {target_group}.[/yellow]"
            )
    else:
        role_arn = _ensure_role(iam, account_id, target_group)
        if role_arn is None:
            _print_manual_steps(account_id, target_group, existing)
            return False

    # ── 3. Logging configuration (merged, never overwritten) ────────────────
    console.print("  [dim]3/3[/dim] Updating model invocation logging ...", end=" ")
    new_config = merged_logging_config(existing, target_group, role_arn)
    deadline = time.monotonic() + _ROLE_PROPAGATION_TIMEOUT
    while True:
        try:
            bedrock.put_model_invocation_logging_configuration(loggingConfig=new_config)
            console.print("[green]✓[/green]")
            break
        except ClientError as exc:
            # A brand-new role takes a few seconds before Bedrock can assume it.
            if exc.response["Error"]["Code"] == "ValidationException" and time.monotonic() < deadline:
                time.sleep(5)
                continue
            console.print(f"[red]failed[/red]: {_err(exc)}")
            return False

    _apply_retention(logs, target_group, retention)
    console.print(
        "\n[bold green]✓ Setup complete![/bold green]\n"
        "Bedrock now logs every model invocation in this region to CloudWatch.\n"
        "[dim]First entries appear within about a minute of your next Bedrock call.[/dim]\n"
        "\nRun [bold]bedrock-lens[/bold] to see your usage."
    )
    return True


def _add_log_group_to_policy(doc: dict | None, resource: str) -> dict:
    """Return `doc` with `resource` added to its logs-writing Allow statement.

    Every other statement (other actions, Deny, conditions) is kept exactly as
    it is; if no plain logs Allow statement exists, a new one is appended.
    """
    doc = copy.deepcopy(doc) if doc else {"Version": "2012-10-17", "Statement": []}
    statements = doc.get("Statement", [])
    if isinstance(statements, dict):
        statements = [statements]
    doc["Statement"] = statements
    wanted = {"logs:CreateLogStream", "logs:PutLogEvents"}
    for stmt in statements:
        actions = stmt.get("Action", [])
        actions = {actions} if isinstance(actions, str) else set(actions)
        if (stmt.get("Effect") == "Allow" and wanted <= actions
                and "Condition" not in stmt and "Resource" in stmt):
            res = stmt["Resource"]
            res = [res] if isinstance(res, str) else list(res)
            if resource not in res:
                res.append(resource)
            stmt["Resource"] = res
            return doc
    statements.append({"Effect": "Allow", "Action": sorted(wanted), "Resource": [resource]})
    return doc


def _trusts_bedrock(role: dict) -> bool:
    doc = role.get("AssumeRolePolicyDocument") or {}
    if isinstance(doc, str):
        from urllib.parse import unquote
        doc = json.loads(unquote(doc))
    text = json.dumps(doc)
    return "bedrock.amazonaws.com" in text


def _ensure_role(iam, account_id: str, log_group: str) -> str | None:
    """Create or update ROLE_NAME so it may write to `log_group`. Returns its ARN."""
    console.print(f"  [dim]2/3[/dim] IAM role [cyan]{ROLE_NAME}[/cyan] ...", end=" ")
    try:
        role_arn = iam.create_role(
            RoleName=ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(trust_policy(account_id)),
            Description="Allows Amazon Bedrock to write model invocation logs to CloudWatch Logs",
        )["Role"]["Arn"]
        console.print("[green]created[/green]")
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "EntityAlreadyExists":
            console.print(f"[red]failed[/red]: {_err(exc)}")
            return None
        try:
            role = iam.get_role(RoleName=ROLE_NAME)["Role"]
        except ClientError as exc2:
            console.print(f"[red]exists but can't be read[/red]: {_err(exc2)}")
            return None
        role_arn = role["Arn"]
        console.print("[dim]already exists[/dim]")
        if not _trusts_bedrock(role):
            console.print(
                f"  [yellow]Warning: {ROLE_NAME} does not trust bedrock.amazonaws.com, "
                "so Bedrock can't use it. Fix its trust policy (see below).[/yellow]"
            )
            console.print_json(json.dumps(trust_policy(account_id)))

    # The role is account-wide and may already serve other regions or log
    # groups: add this log group to its policy, never replace what's there.
    existing = None
    try:
        existing = iam.get_role_policy(RoleName=ROLE_NAME, PolicyName=POLICY_NAME)["PolicyDocument"]
        if isinstance(existing, str):
            from urllib.parse import unquote
            existing = json.loads(unquote(existing))
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "NoSuchEntity":
            console.print(f"  [red]Could not read the role's policy:[/red] {_err(exc)}")
            return None
    policy = _add_log_group_to_policy(existing, log_group_arn(account_id, log_group))
    try:
        iam.put_role_policy(
            RoleName=ROLE_NAME,
            PolicyName=POLICY_NAME,
            PolicyDocument=json.dumps(policy),
        )
    except ClientError as exc:
        console.print(f"  [red]Could not attach the policy to the role:[/red] {_err(exc)}")
        return None
    return role_arn


def _apply_retention(logs, log_group: str, retention: int | None) -> None:
    if retention is None:
        console.print(
            "  [dim]Tip: re-run with [bold]--retention DAYS[/bold] to set a retention policy, "
            "or [bold]--retention 0[/bold] to remove one.[/dim]"
        )
    elif retention == 0:
        try:
            logs.delete_retention_policy(logGroupName=log_group)
            console.print("  [dim]Retention policy removed: logs never expire.[/dim]")
        except ClientError as exc:
            console.print(f"  [yellow]Warning: could not remove retention policy:[/yellow] {_err(exc)}")
    else:
        try:
            logs.put_retention_policy(logGroupName=log_group, retentionInDays=retention)
            console.print(
                f"  [dim]Retention set to [bold]{retention}[/bold] days on {log_group}. "
                "To remove it, re-run with [bold]--retention 0[/bold].[/dim]"
            )
        except ClientError as exc:
            console.print(f"  [yellow]Warning: could not set retention policy:[/yellow] {_err(exc)}")


def _print_manual_steps(account_id: str, log_group: str, existing: dict) -> None:
    console.print(
        "\n[yellow]Insufficient permissions to set up the IAM role automatically.[/yellow]\n"
        f"Ask your admin to create a role named [bold]{ROLE_NAME}[/bold] with:\n"
    )
    console.print("[bold]Trust policy:[/bold]")
    console.print_json(json.dumps(trust_policy(account_id)))
    console.print("\n[bold]Permission policy:[/bold]")
    console.print_json(json.dumps(permission_policy([log_group_arn(account_id, log_group)])))
    role_arn = f"arn:aws:iam::{account_id}:role/{ROLE_NAME}"
    config = merged_logging_config(existing, log_group, role_arn)
    console.print(
        "\nThen run:\n"
        "  aws bedrock put-model-invocation-logging-configuration \\\n"
        "    --logging-config '" + json.dumps(config) + "'"
    )
