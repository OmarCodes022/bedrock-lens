from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import click
from datetime import datetime, timezone

from botocore.exceptions import BotoCoreError, ClientError
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from .client import handle_client_error, make_service_client, print_log_group_missing
from .cloudwatch import (
    DEFAULT_LOG_GROUP, LogGroupNotFound, aggregate, aggregate_grouped, fetch_log_records,
    get_time_range, hour_bucket, iter_log_events, log_group_from_config, model_id_of, parse_by,
    parse_since, record_timestamp_ms,
)
from .alerts import (
    PARTIAL_NOTE, breach_key, breaches, notification, print_model_breaches, send_notifications,
)
from .health import diagnose, read_logging_config
from .display import (
    SPARK_HOURS, build_period_table, build_table, burn_rate_line, hourly_spend_line,
    period_label, since_label,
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
_MAX_WORKERS     = 8  # regions/accounts read at the same time


class Source(NamedTuple):
    """One account and region to read: a boto3 session and the profile it came from."""
    session: object
    profile: str | None = None
    account: str | None = None  # AWS account ID, when it was looked up


def _parallel(fn, items: list) -> list:
    """fn(item) for each item, concurrently when there are several; results in order.

    An exception raised by fn is re-raised here, in the calling thread.
    """
    if len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(items))) as pool:
        return list(pool.map(fn, items))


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
    unknown = (model_id_of(k, s) for k, s in usage.items()
               if lookup(model_id_of(k, s), region=s.get("region")).needs_pricing)
    return list(dict.fromkeys(unknown))


class _Context:
    """Clients and settings shared by the one-shot and live views."""

    def __init__(self, session, log_group: str | None, out: Console | None = None,
                 profile: str | None = None):
        self.session = session
        self.region  = session.region_name
        self.profile = profile
        self.account: str | None = None  # set by _contexts() when known
        self.label   = ""    # "profile/region" in multi-source runs, set by _contexts()
        self.tags: dict = {}  # '_account'/'_region' to add to each record, set by _contexts()
        self.out     = out  # where client errors go (stderr for csv/json)
        self.logs    = make_service_client(session, "logs", out)
        self.bedrock = make_service_client(session, "bedrock", out)
        self.config  = read_logging_config(self.bedrock)
        # --log-group wins, then the group Bedrock is configured to write to.
        self.log_group = log_group or log_group_from_config(self.config) or DEFAULT_LOG_GROUP

    def problems(self) -> list[str]:
        return diagnose(self.config, make_service_client(self.session, "iam", self.out), self.region)

    def tag(self, records: list[dict]) -> list[dict]:
        """Mark records with their account and region, in multi-source runs."""
        if self.tags:
            for r in records:
                if "_region" in self.tags:
                    r["_region"] = self.tags["_region"]
                if "_account" in self.tags:
                    # The account ID Bedrock logged, else the one looked up, else the profile name.
                    r["_account"] = str(r.get("accountId") or self.tags["_account"])
        return records

    def record_key(self, record: dict) -> tuple | None:
        """(account, region, eventId) of a record, to drop the same event read twice;
        None when the record has no event ID."""
        eid = record.get("_eventId")
        if not eid:
            return None
        account = record.get("accountId") or self.account or self.profile or ""
        return str(account), self.region, eid


def _dedupe(ctx: _Context, records: list[dict], seen: dict) -> list[dict]:
    """Records whose record_key() is not in seen yet; adds theirs (with the event time)."""
    kept = []
    for r in records:
        key = ctx.record_key(r)
        if key is not None:
            if key in seen:
                continue
            seen[key] = r.get("_timestamp", 0)
        kept.append(r)
    return kept


def _error_text(exc: Exception) -> str:
    """One line for an AWS error: 'AccessDeniedException: ...' or the botocore error."""
    if isinstance(exc, ClientError):
        err = exc.response.get("Error", {})
        return f"{err.get('Code', 'ClientError')}: {err.get('Message', '')}".rstrip(": ")
    return f"{type(exc).__name__}: {exc}"


def _contexts(sources: list[Source], log_group: str | None,
              out: Console | None) -> tuple[list[_Context], int]:
    """One _Context per source, created concurrently, with pricing loaded for each region.

    Returns (contexts, number of sources that failed). With a single source, AWS
    errors propagate as in 1.0.0 (friendly_aws_errors explains them); with
    several, a source that fails is reported on `out` and left out.
    """
    multi = len(sources) > 1
    multi_region  = len({s.session.region_name for s in sources}) > 1
    multi_account = len({s.profile for s in sources}) > 1

    def build(src: Source):
        if not multi:
            return _Context(src.session, log_group, out, src.profile)
        try:
            return _Context(src.session, log_group, out, src.profile)
        except (ClientError, BotoCoreError) as exc:
            return exc

    ctxs: list[_Context] = []
    failed = 0
    for src, result in zip(sources, _parallel(build, sources)):
        label = "/".join(x for x in (src.profile if multi_account else None,
                                     src.session.region_name if multi_region else None) if x)
        if isinstance(result, Exception):
            failed += 1
            (out or console).print(f"[red]Could not read {label}:[/red] {_error_text(result)}")
            continue
        result.label = label
        if multi_region:
            result.tags["_region"] = result.region
        result.account = src.account
        if multi_account:
            result.tags["_account"] = src.account or result.profile or "default"
        ctxs.append(result)
    # Pricing is loaded once per region; later regions merge names and prefixes.
    first: dict[str, _Context] = {}
    for c in ctxs:
        first.setdefault(c.region, c)
    for i, c in enumerate(first.values()):
        if i:
            init_pricing(c.region, c.bedrock, session=c.session, merge=True)
        else:
            init_pricing(c.region, c.bedrock, session=c.session)
    return ctxs, failed


def _problems(ctx: _Context, multi: bool) -> list[str]:
    """Labelled logging problems of ctx; in multi-source runs a failed check is just skipped."""
    if not multi:
        return _labelled(ctx, ctx.problems())
    try:
        return _labelled(ctx, ctx.problems())
    except (ClientError, BotoCoreError):
        return []


def _labelled(ctx: _Context, problems: list[str]) -> list[str]:
    return [f"{ctx.label}: {p}" for p in problems] if ctx.label else problems


def _print_problems(problems: list[str], out: Console | None = None) -> None:
    for problem in problems:
        (out or console).print(f"[yellow]![/yellow] {problem}")


def _print_threshold(cost: float, threshold: float, out: Console | None = None) -> None:
    (out or console).print(
        f"[bold red]THRESHOLD EXCEEDED:[/bold red]  ${cost:.4f} >= ${threshold:.2f}"
    )


def run_once(session, period: str, threshold: float | None, since: str | None,
             log_group: str | None = None, by: str | None = None,
             output: str = "table", sources: list[Source] | None = None,
             model_thresholds: list[tuple[str, float]] | None = None,
             notify: list[str] | None = None, failed: int = 0) -> int:
    """Print the usage for one time range. Returns the process exit code.

    Pass `sources` to read several accounts and regions (session is then ignored).
    `failed` counts sources that already failed before the call (--all-regions
    regions that could not be checked): the data is then partial and the run exits 1.
    """
    start_ms, end_ms, label = _resolve(period, since)
    # With --output csv/json, stdout carries only the data; everything else goes to stderr.
    machine = output != "table"
    status = err_console if machine else console
    sources = sources or [Source(session)]
    multi = len(sources) > 1
    ctxs, failed_sources = _contexts(sources, log_group, status)
    failed_sources += failed

    for ctx in ctxs:
        where = f" ({ctx.label})" if ctx.label else ""
        status.print(f"[dim]Fetching {label} from {ctx.log_group}{where}...[/dim]")

    # With several sources, BotoCoreError (timeouts, unreachable endpoints) only
    # fails that source; with one it propagates to friendly_aws_errors, as in 1.0.0.
    catch = (LogGroupNotFound, ClientError, BotoCoreError) if multi else (LogGroupNotFound, ClientError)

    def fetch(ctx: _Context):
        where = f" in {ctx.label}" if ctx.label else ""
        try:
            return ctx.tag(fetch_log_records(
                ctx.logs, start_ms, end_ms, ctx.log_group,
                on_fallback=lambda reason: status.print(
                    f"[dim]Logs Insights unavailable{where} ({reason}), reading events directly. "
                    "This can take longer.[/dim]"
                ),
            ))
        except catch as exc:
            return exc

    records: list[dict] = []
    ok_ctxs: list[_Context] = []
    seen_keys: dict = {}  # safety net: the same account and region read through two sources
    for ctx, result in zip(ctxs, _parallel(fetch, ctxs)):
        if not isinstance(result, Exception):
            records += _dedupe(ctx, result, seen_keys) if multi else result
            ok_ctxs.append(ctx)
            continue
        failed_sources += 1
        if ctx.label:
            status.print(f"[bold]{ctx.label}:[/bold]")
        if isinstance(result, LogGroupNotFound):
            print_log_group_missing(ctx.log_group, status)
            _print_problems(_problems(ctx, multi), status)
        elif isinstance(result, ClientError):
            handle_client_error(result, ctx.log_group, status)
        else:
            status.print(f"[red]Could not read {ctx.label}:[/red] {_error_text(result)}")
    # With several sources, the ones that worked are still shown; the run exits 1.
    failed = failed_sources > 0
    if not ok_ctxs:
        return EXIT_ERROR

    usage = aggregate(records)
    periods = aggregate_grouped(records, by) if by else None
    problems = [p for ps in _parallel(lambda c: _problems(c, multi), ok_ctxs) for p in ps]

    if not usage:
        status.print(f"\n[yellow]No Bedrock invocations found for {label}.[/yellow]")
        if problems:
            _print_problems(problems, status)
        else:
            status.print(
                "[dim]Logging looks healthy. New calls appear within about a minute.[/dim]"
            )
        if not machine:
            return EXIT_ERROR if failed else EXIT_OK

    unknown = _collect_unknown_models(usage)
    if machine:
        if unknown:
            status.print(
                f"[yellow]No price for {', '.join(unknown)}: cost is empty. "
                "Run without --output to enter one.[/yellow]"
            )
        if output == "csv":
            click.echo(to_csv(usage, periods, by), nl=False)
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
            kind, tag = parse_by(by)
            table = build_period_table(periods, title=f"{title}, by {by}",
                                       header=f"Tag: {tag}" if kind == "tag" else "Period",
                                       ordered=kind == "tag")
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

    found = breaches(usage, threshold, model_thresholds) if usage else []
    if found:
        _report_breaches(found, status, partial=failed)
        if notify:
            send_notifications(notify, notification(found, usage, threshold, label, partial=failed),
                               ctxs[0].session, err_console)
    # Incomplete data wins over a breach: exit 1 when a source failed, else 3.
    if failed:
        return EXIT_ERROR
    return EXIT_THRESHOLD_EXCEEDED if found else EXIT_OK


def _report_breaches(found: list[dict], status: Console, blank_line: bool = False,
                     partial: bool = False) -> None:
    """The global threshold line where it always went, per-model lines on stderr."""
    for b in found:
        if b["type"] == "total":
            if blank_line:
                status.print()
            _print_threshold(b["cost_usd"], b["threshold_usd"], status)
    print_model_breaches(found, err_console)
    if partial:
        err_console.print(f"[yellow]Warning: {PARTIAL_NOTE}; the spend above is incomplete.[/yellow]")


def run_live(session, period: str, threshold: float | None, since: str | None,
             log_group: str | None = None, sources: list[Source] | None = None,
             model_thresholds: list[tuple[str, float]] | None = None,
             notify: list[str] | None = None, failed: int = 0) -> int:
    """Live tail until Ctrl+C. Returns 1 if a source failed to set up, else 3 if a
    threshold was crossed, else 0.

    Each threshold (global or per model) is reported, and notified, once:
    when first crossed.

    Pass `sources` to tail several accounts and regions (session is then ignored).
    """
    sources = sources or [Source(session)]
    multi = len(sources) > 1
    ctxs, failed_sources = _contexts(sources, log_group, None)
    failed_sources += failed
    if not ctxs:
        return EXIT_ERROR
    catch = (ClientError, BotoCoreError) if multi else ClientError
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
    # Per source: eventId -> event timestamp. Pruned every poll so memory stays
    # bounded in long sessions: events older than the poll window can't come back.
    seen: dict[int, dict[str, int]] = {i: {} for i in range(len(ctxs))}
    errors: dict[int, str] = {}
    seen_all: dict[tuple, int] = {}  # record_key() -> event time, across sources (multi only)
    poll_from: dict[int, int] = {i: start_ms for i in range(len(ctxs))}
    alerted: set[tuple] = set()  # breach_key() of the thresholds already reported

    def poll(i: int, to_ms: int):
        """New records of source i up to to_ms, or an error message."""
        ctx, from_ms = ctxs[i], poll_from[i]
        for eid in [e for e, ts in seen[i].items() if ts < from_ms]:
            del seen[i][eid]
        new_records = []
        new_ids: dict[str, int] = {}
        try:
            for r in iter_log_events(ctx.logs, from_ms, to_ms, ctx.log_group):
                eid = r.get("_eventId", "")
                if eid in seen[i] or eid in new_ids:
                    continue
                if eid:
                    new_ids[eid] = r.get("_timestamp", to_ms)
                new_records.append(r)
        except LogGroupNotFound:
            return f"Log group not found: {ctx.log_group}"
        except catch as exc:
            if isinstance(exc, ClientError):
                return f"AWS error: {exc.response['Error']['Code']}, retrying"
            return f"AWS error: {type(exc).__name__}, retrying"
        return new_records, new_ids

    def ingest() -> None:
        """Fetch new events from every source. A source's window only moves
        forward after a successful poll, so a temporary failure (throttling,
        network) never drops events."""
        to_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        oldest = min(poll_from.values())
        for key in [k for k, ts in seen_all.items() if ts < oldest]:
            del seen_all[key]
        results = _parallel(lambda i: poll(i, to_ms), list(range(len(ctxs))))
        next_from = int(datetime.now(timezone.utc).timestamp() * 1000) - _LIVE_OVERLAP_MS
        for i, result in enumerate(results):
            if isinstance(result, str):
                errors[i] = f"{ctxs[i].label}: {result}" if ctxs[i].label else result
                continue
            errors.pop(i, None)
            new_records, new_ids = result
            if multi:
                new_records = _dedupe(ctxs[i], new_records, seen_all)
            seen[i].update(new_ids)  # only after the whole poll succeeded
            ctxs[i].tag(new_records)
            aggregate(new_records, into=usage)
            for r in new_records:
                aggregate([r], into=hourly.setdefault(hour_bucket(record_timestamp_ms(r) or to_ms), {}))
            poll_from[i] = max(start_ms, next_from)
        for old in sorted(hourly)[:-(SPARK_HOURS + 1)]:
            del hourly[old]

    def render(last_update: str) -> Panel:
        body = build_table(usage) if usage else Text("Waiting for Bedrock invocations...", style="dim italic")
        spark = hourly_spend_line(hourly, start_ms, int(time.time() * 1000)) if usage else None
        if spark:
            body = Group(body, Text.from_markup(spark))
        notes = [f"[red]{errors[i]}[/red]" for i in sorted(errors)]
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
    ingest()
    if errors or not usage:
        for ctx in ctxs:
            _print_problems(_problems(ctx, multi))

    # Prompt for any unknown models before the live display takes over the terminal
    unknown = _collect_unknown_models(usage)
    if unknown:
        _prompt_for_pricing(unknown)

    # The first poll after the initial load starts from now, minus the overlap.
    now_from = int(datetime.now(timezone.utc).timestamp() * 1000) - _LIVE_OVERLAP_MS
    for i in poll_from:
        poll_from[i] = max(start_ms, now_from)

    with Live(render(datetime.now().strftime("%H:%M:%S")), refresh_per_second=2, console=console) as live:
        try:
            while True:
                time.sleep(_POLL_SECONDS)
                ingest()
                live.update(render(datetime.now().strftime("%H:%M:%S")))

                new = [b for b in breaches(usage, threshold, model_thresholds)
                       if breach_key(b) not in alerted]
                if new:
                    alerted.update(breach_key(b) for b in new)
                    _report_breaches(new, console, blank_line=True, partial=failed_sources > 0)
                    if notify:
                        send_notifications(notify, notification(new, usage, threshold, label,
                                                                partial=failed_sources > 0),
                                           ctxs[0].session, err_console)
        except KeyboardInterrupt:
            pass

    console.print("[dim]Exited live mode.[/dim]")

    # Models first seen during the session couldn't be priced without breaking
    # the live display; ask now so the next run shows their cost.
    unknown = _collect_unknown_models(usage)
    if unknown:
        _prompt_for_pricing(unknown)

    # Incomplete data wins over a breach: exit 1 when a source failed, else 3.
    if failed_sources:
        return EXIT_ERROR
    return EXIT_THRESHOLD_EXCEEDED if alerted else EXIT_OK
