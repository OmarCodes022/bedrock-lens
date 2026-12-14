from __future__ import annotations

import click
from botocore.exceptions import BotoCoreError, ClientError

import sys

from . import __version__
from .client import console, friendly_aws_errors, make_session
from .alerts import check_notify_target, parse_model_threshold
from .cloudwatch import parse_by, parse_since
from .health import logging_regions
from .runner import Source, err_console, run_once, run_live
from .setup_cmd import run_setup


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, "-V", "--version", prog_name="bedrock-lens")
@click.option("--today",     "period", flag_value="today",     default=True,
              help="Show today's usage (default).")
@click.option("--yesterday", "period", flag_value="yesterday",
              help="Show yesterday's usage.")
@click.option("--week",      "period", flag_value="week",
              help="Show the past 7 days.")
@click.option("--since", default=None, metavar="DURATION",
              help="Show usage for the last N seconds/minutes/hours/days (e.g. 30m, 2h, 1d).")
@click.option("--live",  is_flag=True,
              help="Tail mode: refresh the table as new calls arrive.")
@click.option("--by", default=None, metavar="day|hour|tag:KEY", callback=lambda ctx, param, value:
              _check_by(value),
              help="Break the usage down per local day or hour, or per value of the "
                   "requestMetadata key KEY (tag:app), with subtotals.")
@click.option("--output", "-o", "output", type=click.Choice(["table", "csv", "json"]),
              default="table", show_default=True,
              help="Output format. csv and json write only data to stdout (status lines go to "
                   "stderr); columns: [period or tag,] model_id, model, calls, input_tokens, "
                   "output_tokens, cache_write_tokens, cache_read_tokens, total_tokens, "
                   "cost_usd, cost_per_call_usd, price_known[, account][, region] (account and "
                   "region only when several profiles or regions are read).")
@click.option("--threshold", type=float, default=None, metavar="DOLLARS",
              help="Print a warning when total spend (priced models only) crosses this amount, "
                   "and exit with code 3 (0 otherwise, 1 on errors, 2 on invalid options).")
@click.option("--threshold-model", "model_thresholds", multiple=True, metavar="MODEL=USD",
              callback=lambda ctx, param, values: _parse_model_thresholds(values),
              help="Like --threshold, for one model or family (case-insensitive): its model "
                   "ID or display name, an ID prefix ending at a version (claude-sonnet-4 "
                   "matches Claude Sonnet 4, not 4.5), or a glob with * (*haiku*). E.g. "
                   "claude-3-haiku=1.50. Repeatable; exits with code 3 when any is exceeded.")
@click.option("--notify", multiple=True, metavar="URL|sns:TOPIC_ARN",
              callback=lambda ctx, param, values: _check_notify(values),
              help="When a threshold is exceeded, POST a JSON alert to this webhook URL or "
                   "publish it to this SNS topic (sns:arn:aws:sns:...). Once per run, or once "
                   "per threshold in live mode. Repeatable.")
@click.option("--region",  multiple=True, envvar="AWS_DEFAULT_REGION",
              help="AWS region (default: from env / ~/.aws/config). Repeat it (or separate "
                   "with commas) to add up several regions.")
@click.option("--all-regions", is_flag=True,
              help="Read every region where Bedrock model invocation logging to CloudWatch "
                   "is turned on.")
@click.option("--profile", multiple=True, envvar="AWS_PROFILE",
              help="AWS named profile. Repeat it (or separate with commas) to add up several "
                   "accounts.")
@click.option("--setup", is_flag=True, is_eager=True,
              help="Run one-time setup to enable Bedrock model invocation logging.")
@click.option("--log-group", default=None, envvar="BEDROCK_LENS_LOG_GROUP", metavar="NAME",
              help="CloudWatch log group to read (default: the one Bedrock logging is configured with).")
@click.option("--yes", "-y", "assume_yes", is_flag=True,
              help="With --setup: apply changes without asking for confirmation.")
@click.option("--retention", type=click.IntRange(min=0), default=None, metavar="DAYS",
              help="Set log retention in days when running --setup (0 = never expire). Omit to leave existing policy unchanged.")
def main(
    period: str,
    live: bool,
    threshold: float | None,
    model_thresholds: list[tuple[str, float]],
    notify: tuple[str, ...],
    since: str | None,
    by: str | None,
    output: str,
    region: tuple[str, ...],
    all_regions: bool,
    profile: tuple[str, ...],
    setup: bool,
    log_group: str | None,
    assume_yes: bool,
    retention: int | None,
) -> None:
    """Monitor AWS Bedrock token usage and costs in real time.

    \b
    Examples
    --------
      bedrock-lens                          # today's usage
      bedrock-lens --week                   # past 7 days
      bedrock-lens --since 2h               # last 2 hours
      bedrock-lens --since 30d --by day     # one row group per day
      bedrock-lens --week --by tag:app      # per requestMetadata "app" value
      bedrock-lens --week -o csv > week.csv # export as CSV (or json)
      bedrock-lens --since 30m --live       # live tail for the last 30 min
      bedrock-lens --live --threshold 2.00  # alert at $2
      bedrock-lens --threshold-model '*haiku*=1.50'      # alert when Haiku costs $1.50
      bedrock-lens --live --threshold 5 --notify https://hooks.slack.com/...
      bedrock-lens --setup                  # one-time setup wizard
      bedrock-lens --setup --retention 90   # setup + set 90-day log retention
      bedrock-lens --setup --retention 0    # setup + remove retention policy
      bedrock-lens --log-group my/group     # read a custom log group
      bedrock-lens --region us-east-1 --region eu-west-1   # add up two regions
      bedrock-lens --all-regions            # every region with logging on
      bedrock-lens --profile prod --profile dev            # add up two accounts
    """
    if since:
        try:
            parse_since(since)
        except ValueError as exc:
            raise click.BadParameter(str(exc), param_hint="--since") from exc

    if live and not setup:
        if by:
            raise click.UsageError("--by is not available with --live.")
        if output != "table":
            raise click.UsageError("--output csv/json is not available with --live.")

    if notify and threshold is None and not model_thresholds:
        raise click.UsageError("--notify needs --threshold or --threshold-model.")

    regions = _split(region)
    profiles = _split(profile)
    if all_regions and regions:
        raise click.UsageError("Use either --region or --all-regions, not both.")
    if setup and (all_regions or len(regions) > 1 or len(profiles) > 1):
        raise click.UsageError("--setup works on one region and one profile at a time.")

    # With --output csv/json, stdout carries only data: errors go to stderr.
    errors = err_console if output != "table" else None

    with friendly_aws_errors(errors):
        sources, unchecked = _sources(regions, profiles, all_regions, errors)
        session = sources[0].session
        if setup:
            ok = run_setup(session, retention, log_group, assume_yes)
            sys.exit(0 if ok else 1)
        multi = sources if len(sources) > 1 else None
        if live:
            code = run_live(session, period, threshold, since, log_group, sources=multi,
                            model_thresholds=model_thresholds, notify=list(notify),
                            failed=unchecked)
        else:
            code = run_once(session, period, threshold, since, log_group, by=by, output=output,
                            sources=multi, model_thresholds=model_thresholds,
                            notify=list(notify), failed=unchecked)
    sys.exit(code)


def _parse_model_thresholds(values: tuple[str, ...]) -> list[tuple[str, float]]:
    try:
        return [parse_model_threshold(v) for v in values]
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--threshold-model") from exc


def _check_notify(values: tuple[str, ...]) -> tuple[str, ...]:
    try:
        return tuple(check_notify_target(v) for v in values)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--notify") from exc


def _check_by(value: str | None) -> str | None:
    try:
        parse_by(value)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc
    return value


def _split(values: tuple[str, ...]) -> list[str]:
    """('us-east-1,eu-west-1', 'us-east-1') -> ['us-east-1', 'eu-west-1']."""
    items = (item.strip() for value in values for item in value.split(","))
    return list(dict.fromkeys(item for item in items if item))


def _account_id(session) -> str | None:
    """The AWS account of a session (sts:GetCallerIdentity), or None if it can't be read."""
    try:
        return session.client("sts").get_caller_identity()["Account"]
    except (ClientError, BotoCoreError):
        return None


def _sources(regions: list[str], profiles: list[str], all_regions: bool,
             errors) -> tuple[list[Source], int]:
    """One Source per profile and region (every profile x every region), each with its own session.

    With several profiles, each profile's account is looked up once (sts:GetCallerIdentity),
    and an (account, region) pair already read through an earlier profile is skipped, so
    two profiles of the same account are not counted twice.

    Returns (sources, number of regions that --all-regions could not check).
    """
    out = errors or err_console
    sources: list[Source] = []
    taken: dict[tuple[str, str], str | None] = {}  # (account, region) -> profile reading it
    unchecked = 0
    for profile in profiles or [None]:
        if all_regions:
            found, problems = logging_regions(make_session(None, profile, errors,
                                                           require_region=False))
            for region, problem in problems.items():
                unchecked += 1
                out.print(f"[red]Could not check {region}"
                          + (f" for profile {profile}" if profile else "") + f":[/red] {problem}")
            if not found:
                (errors or console).print(
                    "[yellow]No region with Bedrock model invocation logging to CloudWatch"
                    + (f" for profile {profile}" if profile else "") + ".[/yellow]"
                )
        else:
            found = regions or [None]
        mine = [Source(make_session(region, profile, errors), profile) for region in found]
        if len(profiles) > 1 and mine:
            account = _account_id(mine[0].session)
            if account is None:
                out.print(f"[yellow]Could not identify the account of profile {profile}; "
                          "it is read without checking for duplicates.[/yellow]")
            kept = []
            for src in mine:
                src = src._replace(account=account)
                key = (account, src.session.region_name)
                if account is not None and key in taken:
                    out.print(f"[yellow]Skipping profile {profile} in {key[1]}: account {account} "
                              f"is already read through profile {taken[key]}.[/yellow]")
                    continue
                if account is not None:
                    taken[key] = profile
                kept.append(src)
            mine = kept
        sources += mine
    if not sources:
        (errors or console).print("[dim]Run [bold]bedrock-lens --setup[/bold] in a region first.[/dim]")
        sys.exit(1)
    return sources, unchecked
