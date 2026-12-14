from __future__ import annotations

import click

import sys

from . import __version__
from .client import friendly_aws_errors, make_session
from .cloudwatch import parse_since
from .runner import err_console, run_once, run_live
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
@click.option("--by", type=click.Choice(["day", "hour"]), default=None,
              help="Break the usage down per local day or hour, with subtotals.")
@click.option("--output", "-o", "output", type=click.Choice(["table", "csv", "json"]),
              default="table", show_default=True,
              help="Output format. csv and json write only data to stdout (status lines go to "
                   "stderr); columns: [period,] model_id, model, calls, input_tokens, "
                   "output_tokens, cache_write_tokens, cache_read_tokens, total_tokens, "
                   "cost_usd, cost_per_call_usd, price_known.")
@click.option("--threshold", type=float, default=None, metavar="DOLLARS",
              help="Print a warning when total spend (priced models only) crosses this amount, "
                   "and exit with code 3 (0 otherwise, 1 on errors, 2 on invalid options).")
@click.option("--region",  default=None, envvar="AWS_DEFAULT_REGION",
              help="AWS region (default: from env / ~/.aws/config).")
@click.option("--profile", default=None, envvar="AWS_PROFILE",
              help="AWS named profile.")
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
    since: str | None,
    by: str | None,
    output: str,
    region: str | None,
    profile: str | None,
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
      bedrock-lens --week -o csv > week.csv # export as CSV (or json)
      bedrock-lens --since 30m --live       # live tail for the last 30 min
      bedrock-lens --live --threshold 2.00  # alert at $2
      bedrock-lens --setup                  # one-time setup wizard
      bedrock-lens --setup --retention 90   # setup + set 90-day log retention
      bedrock-lens --setup --retention 0    # setup + remove retention policy
      bedrock-lens --log-group my/group     # read a custom log group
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

    # With --output csv/json, stdout carries only data: errors go to stderr.
    errors = err_console if output != "table" else None
    session = make_session(region, profile, errors)

    with friendly_aws_errors(errors):
        if setup:
            ok = run_setup(session, retention, log_group, assume_yes)
            sys.exit(0 if ok else 1)
        if live:
            code = run_live(session, period, threshold, since, log_group)
        else:
            code = run_once(session, period, threshold, since, log_group, by=by, output=output)
    sys.exit(code)
