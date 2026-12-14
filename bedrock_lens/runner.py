from __future__ import annotations

import time

import click
from datetime import datetime, timezone

from botocore.exceptions import ClientError
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from .client import handle_client_error, make_service_client, print_log_group_missing
from .cloudwatch import (
    DEFAULT_LOG_GROUP, LogGroupNotFound, aggregate, aggregate_by_period, fetch_log_records,
    get_time_range, hour_bucket, iter_log_events, log_group_from_config, parse_since,
    record_timestamp_ms,
)
from .health import diagnose, read_logging_config
from .display import (
    SPARK_HOURS, build_period_table, build_table, burn_rate_line, hourly_spend_line,
    period_label, since_label, total_cost,
)
from .export import to_csv, to_json
from .pricing import init_pricing, lookup, save_override, OVERRIDES_PATH, get_model_display_name

console = Console()
err_console = Console(stderr=True)  # status lines when stdout carries CSV or JSON

# Exit codes, so --threshold can gate CI jobs and cron scripts.
EXIT_OK                 = 0
EXIT_ERROR              = 1
EXIT_THRESHOLD_EXCEEDED = 3  # 2 is click's usage-error code

_POLL_SECONDS    = 5
_LIVE_OVERLAP_MS = 90_000


def _resolve(period: str, since: str | None, live: bool = False) -> tuple[int, int, str]:
    """Return (start_ms, end_ms, label) for either a period or a --since duration."""
    if since:
        start_ms, end_ms = parse_since(since)
        return start_ms, end_ms, since_label(since)
    start_ms, end_ms = get_time_range(period)
    label = period_label(period)
    if live:
        label = f"Since {label}"
    return start_ms, end_ms, label


def _prompt_for_pricing(model_ids: list[str]) -> None:
    """Interactively prompt the user to enter pricing for models not yet in the
    AWS Price List API.  Prices are saved to the user's overrides config file so
    they don't need to be re-entered on subsequent runs.
    """
    if not model_ids:
        return

    console.print(
        "\n[yellow]The following model(s) are missing pricing data "
        "(not yet in the AWS Price List API):[/yellow]"
    )

    for model_id in model_ids:
        console.print(f"\n  [bold cyan]{model_id}[/bold cyan]")

        suggested = get_model_display_name(model_id)
        if suggested != model_id:
            prompt_name = f"  Display name [{suggested}]: "
        else:
            prompt_name = "  Display name (Enter to use model ID): "

        try:
            raw_name = input(prompt_name).strip()
        except (EOFError, KeyboardInterrupt):
            console.print(f"  [dim]Skipped: {model_id} will show N/A cost.[/dim]")
            continue
        display_name = raw_name or suggested

        def _prompt_float(prompt: str, default: float | None = None) -> float | None:
            """Prompt for a float, retrying on bad input. Returns None on skip."""
            while True:
                try:
                    raw = input(prompt).strip()
                    if not raw and default is not None:
                        return default
                    return float(raw)
                except ValueError:
                    hint = "Enter to accept default, or " if default is not None else ""
                    console.print(f"  [red]Invalid value: {hint}please enter a number (or Ctrl+C to skip).[/red]")
                except (EOFError, KeyboardInterrupt):
                    console.print(f"  [dim]Skipped: {model_id} will show N/A cost.[/dim]")
                    return None

        input_per_1m = _prompt_float("  Input price per 1M tokens  (USD): ")
        if input_per_1m is None:
            continue

        output_per_1m = _prompt_float("  Output price per 1M tokens (USD): ")
        if output_per_1m is None:
            continue

        default_cw = round(input_per_1m * 1.25, 4)
        default_cr = round(input_per_1m * 0.10, 4)

        cache_write_per_1m = _prompt_float(
            f"  Cache write price per 1M tokens [{default_cw} (1.25x input), Enter to accept]: ",
            default=default_cw,
        )
        if cache_write_per_1m is None:
            continue

        cache_read_per_1m = _prompt_float(
            f"  Cache read price per 1M tokens  [{default_cr} (0.10x input), Enter to accept]: ",
            default=default_cr,
        )
        if cache_read_per_1m is None:
            continue

        save_override(
            model_id, input_per_1m, output_per_1m,
            cache_write_per_1m, cache_read_per_1m, display_name,
        )
        console.print(f"  [green]Saved to {OVERRIDES_PATH}[/green]")

    console.print()


def _collect_unknown_models(usage: dict[str, dict]) -> list[str]:
    """Return model IDs in usage that have no pricing data."""
    return [mid for mid in usage if lookup(mid).needs_pricing]


class _Context:
    """Clients and settings shared by the one-shot and live views."""

    def __init__(self, session, log_group: str | None, out: Console | None = None):
        self.session = session
        self.region  = session.region_name
        self.out     = out  # where client errors go (stderr for csv/json)
        self.logs    = make_service_client(session, "logs", out)
        self.bedrock = make_service_client(session, "bedrock", out)
        self.config  = read_logging_config(self.bedrock)
        # --log-group wins, then the group Bedrock is configured to write to.
        self.log_group = log_group or log_group_from_config(self.config) or DEFAULT_LOG_GROUP

    def problems(self) -> list[str]:
        return diagnose(self.config, make_service_client(self.session, "iam", self.out), self.region)


def _print_problems(problems: list[str], out: Console | None = None) -> None:
    for problem in problems:
        (out or console).print(f"[yellow]![/yellow] {problem}")


def _print_threshold(cost: float, threshold: float, out: Console | None = None) -> None:
    (out or console).print(
        f"[bold red]THRESHOLD EXCEEDED:[/bold red]  ${cost:.4f} >= ${threshold:.2f}"
    )


def run_once(session, period: str, threshold: float | None, since: str | None,
             log_group: str | None = None, by: str | None = None,
             output: str = "table") -> int:
    """Print the usage for one time range. Returns the process exit code."""
    start_ms, end_ms, label = _resolve(period, since)
    # With --output csv/json, stdout carries only the data; everything else goes to stderr.
    machine = output != "table"
    status = err_console if machine else console
    ctx = _Context(session, log_group, status)

    init_pricing(ctx.region, ctx.bedrock, session=session)
    status.print(f"[dim]Fetching {label} from {ctx.log_group}...[/dim]")

    try:
        records = fetch_log_records(
            ctx.logs, start_ms, end_ms, ctx.log_group,
            on_fallback=lambda reason: status.print(
                f"[dim]Logs Insights unavailable ({reason}), reading events directly. "
                "This can take longer.[/dim]"
            ),
        )
    except LogGroupNotFound:
        print_log_group_missing(ctx.log_group, status)
        _print_problems(ctx.problems(), status)
        return EXIT_ERROR
    except ClientError as exc:
        handle_client_error(exc, ctx.log_group, status)
        return EXIT_ERROR

    usage = aggregate(records)
    periods = aggregate_by_period(records, by) if by else None
    problems = ctx.problems()

    if not usage:
        status.print(f"\n[yellow]No Bedrock invocations found for {label}.[/yellow]")
        if problems:
            _print_problems(problems, status)
        else:
            status.print(
                "[dim]Logging looks healthy. New calls appear within about a minute.[/dim]"
            )
        if not machine:
            return EXIT_OK

    unknown = _collect_unknown_models(usage)
    if machine:
        if unknown:
            status.print(
                f"[yellow]No price for {', '.join(unknown)}: cost is empty. "
                "Run without --output to enter one.[/yellow]"
            )
        if output == "csv":
            click.echo(to_csv(usage, periods), nl=False)
        else:
            click.echo(to_json(usage, periods, label=label, start_ms=start_ms,
                               end_ms=end_ms, by=by), nl=False)
        if usage:
            _print_problems(problems, status)
    else:
        if unknown:
            _prompt_for_pricing(unknown)

        title = f"Bedrock Usage: {label}"
        if periods is not None:
            table = build_period_table(periods, title=f"{title}, by {by}")
        else:
            table = build_table(usage, title=title)
        console.print()
        console.print(table)
        if period == "today" and not since:
            line = burn_rate_line(usage, start_ms, end_ms)
            if line:
                console.print(line)
        console.print()
        _print_problems(problems)

    if threshold is not None and usage:
        cost = total_cost(usage)
        if cost >= threshold:
            _print_threshold(cost, threshold, status)
            return EXIT_THRESHOLD_EXCEEDED
    return EXIT_OK


def run_live(session, period: str, threshold: float | None, since: str | None,
             log_group: str | None = None) -> int:
    """Live tail until Ctrl+C. Returns 3 if the threshold was crossed, else 0."""
    ctx = _Context(session, log_group)
    init_pricing(ctx.region, ctx.bedrock, session=session)
    start_ms, _, label = _resolve(period, since, live=True)

    # --since gives a relative label that goes stale as the tool runs.
    # Show the duration + the pinned anchor time so it's always unambiguous.
    if since:
        start_dt = datetime.fromtimestamp(start_ms / 1000)
        if start_dt.date() < datetime.now().date():
            anchor = start_dt.strftime("%b %d, %H:%M")
        else:
            anchor = start_dt.strftime("%H:%M:%S")
        label = f"Last {since} · from {anchor}"

    usage: dict[str, dict] = {}
    hourly: dict[int, dict[str, dict]] = {}  # UTC hour bucket -> usage, for the sparkline
    # eventId -> event timestamp. Pruned every poll so memory stays bounded
    # in long sessions: events older than the poll window can't come back.
    seen: dict[str, int] = {}
    threshold_alerted = False
    status = {"error": ""}

    def ingest(from_ms: int) -> bool:
        """Fetch new events since from_ms. Returns False if the poll failed."""
        to_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        for eid in [e for e, ts in seen.items() if ts < from_ms]:
            del seen[eid]
        new_records = []
        new_ids: dict[str, int] = {}
        try:
            for r in iter_log_events(ctx.logs, from_ms, to_ms, ctx.log_group):
                eid = r.get("_eventId", "")
                if eid in seen or eid in new_ids:
                    continue
                if eid:
                    new_ids[eid] = r.get("_timestamp", to_ms)
                new_records.append(r)
        except LogGroupNotFound:
            status["error"] = f"Log group not found: {ctx.log_group}"
            return False
        except ClientError as exc:
            status["error"] = f"AWS error: {exc.response['Error']['Code']}, retrying"
            return False
        status["error"] = ""
        seen.update(new_ids)  # only after the whole poll succeeded
        aggregate(new_records, into=usage)
        for r in new_records:
            aggregate([r], into=hourly.setdefault(hour_bucket(record_timestamp_ms(r) or to_ms), {}))
        for old in sorted(hourly)[:-(SPARK_HOURS + 1)]:
            del hourly[old]
        return True

    def render(last_update: str) -> Panel:
        body = build_table(usage) if usage else Text("Waiting for Bedrock invocations...", style="dim italic")
        spark = hourly_spend_line(hourly, start_ms, int(time.time() * 1000)) if usage else None
        if spark:
            body = Group(body, Text.from_markup(spark))
        notes = []
        if status["error"]:
            notes.append(f"[red]{status['error']}[/red]")
        if _collect_unknown_models(usage):
            notes.append("[yellow]N/A = price unknown, you'll be asked on exit[/yellow]")
        note = ("  •  " + "  •  ".join(notes)) if notes else ""
        return Panel(
            body,
            title=f"[bold]Bedrock Live Monitor[/bold]  [dim]{label}[/dim]",
            subtitle=(
                f"[dim]Last updated: {last_update}"
                f"  •  refreshing every {_POLL_SECONDS}s"
                f"  •  Ctrl+C to exit[/dim]{note}"
            ),
            border_style="blue",
        )

    console.print("[dim]Loading initial data...[/dim]")
    ingest(start_ms)
    if status["error"] or not usage:
        _print_problems(ctx.problems())

    # Prompt for any unknown models before the live display takes over the terminal
    unknown = _collect_unknown_models(usage)
    if unknown:
        _prompt_for_pricing(unknown)

    poll_from_ms = int(datetime.now(timezone.utc).timestamp() * 1000) - _LIVE_OVERLAP_MS

    with Live(render(datetime.now().strftime("%H:%M:%S")), refresh_per_second=2, console=console) as live:
        try:
            while True:
                time.sleep(_POLL_SECONDS)
                # Only move the window forward after a successful poll, so a
                # temporary failure (throttling, network) never drops events.
                if ingest(max(start_ms, poll_from_ms)):
                    poll_from_ms = int(datetime.now(timezone.utc).timestamp() * 1000) - _LIVE_OVERLAP_MS
                live.update(render(datetime.now().strftime("%H:%M:%S")))

                if threshold is not None and not threshold_alerted:
                    cost = total_cost(usage)
                    if cost >= threshold:
                        threshold_alerted = True
                        console.print()
                        _print_threshold(cost, threshold)
        except KeyboardInterrupt:
            pass

    console.print("[dim]Exited live mode.[/dim]")

    # Models first seen during the session couldn't be priced without breaking
    # the live display; ask now so the next run shows their cost.
    unknown = _collect_unknown_models(usage)
    if unknown:
        _prompt_for_pricing(unknown)

    return EXIT_THRESHOLD_EXCEEDED if threshold_alerted else EXIT_OK
