from __future__ import annotations

from datetime import datetime, timedelta

from rich import box
from rich.table import Table

from .cloudwatch import hour_bucket, hour_labels, model_id_of, period_sort_key
from .pricing import lookup


def period_label(period: str) -> str:
    now = datetime.now()
    if period == "today":
        return f"Today ({now.strftime('%Y-%m-%d')})"
    if period == "yesterday":
        y = now - timedelta(days=1)
        return f"Yesterday ({y.strftime('%Y-%m-%d')})"
    if period == "week":
        return "Past 7 Days"
    return period


def since_label(value: str) -> str:
    unit_names = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}
    v = value.strip().lower()
    unit = unit_names.get(v[-1], v[-1])
    amount = v[:-1].rstrip()
    amount = amount.rstrip("0").rstrip(".") if "." in amount else amount
    return f"Last {amount} {unit}"


def _fmt_tokens(n: int) -> str:
    """Format a token count.  Use compact K/M suffixes for values ≥ 10,000
    so that large cache token counts don't overflow the table columns.
    """
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 10_000:
        return f"{n / 1_000:.1f}K"
    return f"{n:,}"


def _fmt_cost(cost: float, known: bool, digits: int = 4) -> str:
    if not known:
        return "[dim]N/A[/dim]"
    return f"${cost:.{digits}f}"


def model_cost(model_id: str, stats: dict) -> tuple[float, bool]:
    """Return (estimated cost in USD, price known) for one model's usage."""
    p = lookup(model_id, prefer_global=stats.get("is_global", False), region=stats.get("region"))
    cost = (
        stats["input_tokens"]              * p.input_per_1m
        + stats["output_tokens"]           * p.output_per_1m
        + stats.get("cache_write_tokens", 0) * p.cache_write_per_1m
        + stats.get("cache_read_tokens",  0) * p.cache_read_per_1m
    ) / 1_000_000
    return cost, not p.needs_pricing


def _has_cache(usages) -> bool:
    return any(
        s.get("cache_write_tokens", 0) + s.get("cache_read_tokens", 0) > 0
        for usage in usages for s in usage.values()
    )


class _Totals:
    def __init__(self) -> None:
        self.calls = self.inp = self.out = self.cw = self.cr = 0
        self.cost = 0.0
        self.known = True

    def add(self, stats: dict, cost: float, known: bool) -> None:
        self.calls += stats["calls"]
        self.inp   += stats["input_tokens"]
        self.out   += stats["output_tokens"]
        self.cw    += stats.get("cache_write_tokens", 0)
        self.cr    += stats.get("cache_read_tokens", 0)
        self.cost  += cost
        self.known  = self.known and known

    def cells(self, has_cache: bool) -> list[str]:
        cells = [str(self.calls), _fmt_tokens(self.inp)]
        if has_cache:
            cells += [_fmt_tokens(self.cw), _fmt_tokens(self.cr)]
        cells += [_fmt_tokens(self.out)]
        if not has_cache:
            cells += [_fmt_tokens(self.inp + self.out)]
        per_call = self.cost / self.calls if self.calls else 0.0
        cells += [_fmt_cost(self.cost, self.known), _fmt_cost(per_call, self.known, 6)]
        return cells


def build_table(usage: dict[str, dict], title: str = "") -> Table:
    """Build a Rich Table summarising token usage and estimated cost.

    Cache Write and Cache Read columns are shown only when at least one model
    in the current window has cache activity, keeping the table compact for
    workloads that don't use prompt caching. Account and Region columns are
    shown only for usage gathered from several accounts or regions.
    """
    return _build([(None, usage)], title)


def build_period_table(periods: dict[str, dict[str, dict]], title: str = "",
                       header: str = "Period", ordered: bool = False) -> Table:
    """Like build_table, but rows are grouped by period (day or hour) with a
    subtotal row after each period, in chronological order.

    `header` names the group column; with ordered=True the groups keep their
    order (used for tag values) instead of being sorted as periods.
    """
    groups = list(periods.items()) if ordered else sorted(
        periods.items(), key=lambda item: period_sort_key(item[0]))
    return _build(groups, title, header)


def source_columns(usages) -> tuple[bool, bool]:
    """(has account, has region): whether any usage entry carries them."""
    stats = [s for usage in usages for s in usage.values()]
    return any("account" in s for s in stats), any("region" in s for s in stats)


def _build(groups: list[tuple[str | None, dict[str, dict]]], title: str,
           header: str = "Period") -> Table:
    by_period = any(period is not None for period, _ in groups)
    has_cache = _has_cache(usage for _, usage in groups)
    has_account, has_region = source_columns(usage for _, usage in groups)

    table = Table(
        title=title,
        box=box.ROUNDED,
        show_footer=True,
        expand=False,
        title_style="bold",
    )
    lead = 0  # columns before Model
    if by_period:
        table.add_column(header,      style="white",        no_wrap=True,    footer="TOTAL")
        lead += 1
    if has_account:
        table.add_column("Account",   style="white",        no_wrap=True,
                         footer="" if lead else "TOTAL")
        lead += 1
    if has_region:
        table.add_column("Region",    style="white",        no_wrap=True,
                         footer="" if lead else "TOTAL")
        lead += 1
    table.add_column("Model",         style="cyan",         no_wrap=True,
                     footer="" if lead else "TOTAL")
    table.add_column("Calls",         style="bright_white", justify="right", footer_style="bold")
    table.add_column("Input Tokens",  style="green",        justify="right", footer_style="bold green")
    if has_cache:
        table.add_column("Cache Write", style="blue",       justify="right", footer_style="bold blue")
        table.add_column("Cache Read",  style="cyan",       justify="right", footer_style="bold cyan")
    table.add_column("Output Tokens", style="yellow",       justify="right", footer_style="bold yellow")
    if not has_cache:
        table.add_column("Total Tokens", style="white",     justify="right", footer_style="bold white")
    table.add_column("Est. Cost",     style="magenta",      justify="right", footer_style="bold magenta")
    table.add_column("Cost/Call",     style="magenta",      justify="right", footer_style="bold magenta")

    grand = _Totals()
    for period, usage in groups:
        sub = _Totals()
        first = True
        for key, stats in sorted(usage.items()):
            model_id = model_id_of(key, stats)
            cost, known = model_cost(model_id, stats)
            sub.add(stats, cost, known)
            grand.add(stats, cost, known)

            row = _Totals()
            row.add(stats, cost, known)
            name = lookup(model_id, prefer_global=stats.get("is_global", False),
                          region=stats.get("region")).display_name
            prefix = [str(period) if first else ""] if by_period else []
            if has_account:
                prefix.append(stats.get("account", ""))
            if has_region:
                prefix.append(stats.get("region", ""))
            table.add_row(*prefix, name, *row.cells(has_cache))
            first = False
        if by_period:
            table.add_row(*[""] * lead, "[dim]subtotal[/dim]", *sub.cells(has_cache),
                          style="bold", end_section=True)

    offset = lead + 1
    for i, cell in enumerate(grand.cells(has_cache)):
        table.columns[offset + i].footer = cell

    return table


def total_cost(usage: dict[str, dict]) -> float:
    """Estimated cost of the priced models only (unpriced models count as $0)."""
    return sum(cost for cost, known in (model_cost(model_id_of(k, s), s) for k, s in usage.items())
               if known)


def _money(value: float) -> str:
    return f"${value:.2f}" if value >= 1 else f"${value:.4f}"


def burn_rate_line(usage: dict[str, dict], start_ms: int, now_ms: int) -> str | None:
    """One line with the $/hour since start_ms and a projection to the end of
    that local day, or None when too little time has passed to say anything."""
    elapsed_h = (now_ms - start_ms) / 3_600_000
    if elapsed_h < 5 / 60 or not usage:
        return None
    day_end = datetime.fromtimestamp(start_ms / 1000).replace(
        hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    remaining_h = max(0.0, (day_end.timestamp() * 1000 - now_ms) / 3_600_000)

    cost = total_cost(usage)
    rate = cost / elapsed_h
    projected = cost + rate * remaining_h
    partial = any(not model_cost(model_id_of(k, s), s)[1] for k, s in usage.items())
    note = " (priced models only)" if partial else ""
    return (
        f"[dim]Burn rate:[/dim] [bold]{_money(rate)}/h[/bold] so far today"
        f"[dim], about[/dim] [bold]{_money(projected)}[/bold] [dim]by end of day at this pace{note}[/dim]"
    )


_SPARK = "▁▂▃▄▅▆▇█"
SPARK_HOURS = 24


def sparkline(values: list[float]) -> str:
    """Unicode sparkline. Zero is the lowest bar; any spend shows at least one step up."""
    top = max(values, default=0)
    if top <= 0:
        return _SPARK[0] * len(values)
    steps = len(_SPARK) - 1
    return "".join(
        _SPARK[0] if v <= 0 else _SPARK[max(1, round(v / top * steps))] for v in values
    )


def hourly_spend_line(hourly: dict[int, dict[str, dict]], start_ms: int, now_ms: int) -> str | None:
    """'Hourly spend 09:00-14:00 ▁▃█▂▁  this hour $0.12' for the live view.

    hourly maps a UTC hour bucket (cloudwatch.hour_bucket(ts)) to a usage dict;
    the ends of the range are shown in local time. Covers at most the last
    SPARK_HOURS hours; None for windows under 2 hours.
    """
    first = max(start_ms, now_ms - (SPARK_HOURS - 1) * 3_600_000)
    keys = list(range(hour_bucket(first), hour_bucket(now_ms) + 1))
    if len(keys) < 2:
        return None
    labels = hour_labels(keys)
    costs = [total_cost(hourly.get(k, {})) for k in keys]
    return (
        f"[dim]Hourly spend {labels[keys[0]][11:]}-{labels[keys[-1]][11:]}[/dim] "
        f"[magenta]{sparkline(costs)}[/magenta]  "
        f"[dim]this hour[/dim] {_money(costs[-1])}"
    )
