"""Machine-readable output for --output csv and --output json.

Column names are part of the public interface: add new ones at the end, never
rename or remove them.

  period             local day (YYYY-MM-DD) or hour (YYYY-MM-DD HH:MM), only with --by;
                     the hour repeated when clocks go back gets its UTC offset
                     appended to tell the two apart (2026-10-25 02:00 +02:00)
  model_id           normalized Bedrock model ID, e.g. amazon.nova-micro-v1
  model              display name, as in the table
  calls              number of invocations
  input_tokens       input tokens, excluding cache reads and writes
  output_tokens      output tokens
  cache_write_tokens prompt cache write tokens
  cache_read_tokens  prompt cache read tokens
  total_tokens       sum of the four token columns above
  cost_usd           estimated cost in USD; empty (CSV) or null (JSON) when the price is unknown
  cost_per_call_usd  cost_usd divided by calls; empty or null when the price is unknown
  price_known        true when the model has a price
  account            AWS account ID (or profile name), only when several --profile are used
  region             AWS region, only when several regions are read

With --by tag:KEY the first column is "tag" (the requestMetadata value for KEY;
empty in CSV and null in JSON for calls without it) instead of "period".

Costs are written as fixed decimals, rounded to 8 places and never in
scientific notation: CSV pads them to 8 places (0.00000350), JSON writes them
as plain numbers without trailing zeros (0.0000035, 2.0).

JSON output is one object: {"label", "start", "end", "by", "rows": [...], "total": {...}}.
"total" has the same keys as a row without period, model_id and model; its
cost_usd sums the priced models only, its cost_per_call_usd divides that by the
calls to priced models only (null when no call is priced), and its price_known
is false if any model is unpriced. "start" and "end" are ISO 8601 times with the local UTC offset.
"""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime

from .cloudwatch import UNTAGGED, model_id_of, parse_by, period_sort_key
from .display import model_cost, source_columns
from .pricing import lookup

COLUMNS = [
    "model_id", "model", "calls", "input_tokens", "output_tokens",
    "cache_write_tokens", "cache_read_tokens", "total_tokens",
    "cost_usd", "cost_per_call_usd", "price_known",
]
_COST_DIGITS = 8
_COST_KEYS = ("cost_usd", "cost_per_call_usd")


def _fixed(value: float) -> str:
    """'0.00000350' for 3.5e-06: rounded to _COST_DIGITS places, no exponent."""
    return f"{value:.{_COST_DIGITS}f}"


class _JsonCost:
    """A cost that json.dumps must write as a plain decimal number."""

    def __init__(self, value: float):
        self.value = value


_COST_TOKEN = re.compile(r'"\$bedrock-lens-cost:([0-9.]+)\$"')


class _CostEncoder(json.JSONEncoder):
    # json writes floats with repr(), which switches to exponents below 1e-4
    # (3.5e-06). Costs go out as placeholder strings, replaced by the number.
    def default(self, o):
        if isinstance(o, _JsonCost):
            text = _fixed(o.value).rstrip("0")
            return f"$bedrock-lens-cost:{text}0$" if text.endswith(".") else f"$bedrock-lens-cost:{text}$"
        return super().default(o)


def _json_costs(row: dict) -> dict:
    return {k: (_JsonCost(v) if k in _COST_KEYS and v is not None else v) for k, v in row.items()}


def _dumps(report: dict) -> str:
    return _COST_TOKEN.sub(r"\1", json.dumps(report, indent=2, cls=_CostEncoder))


def _counts(stats: dict) -> dict:
    inp = stats["input_tokens"]
    out = stats["output_tokens"]
    cw  = stats.get("cache_write_tokens", 0)
    cr  = stats.get("cache_read_tokens", 0)
    return {
        "calls": stats["calls"],
        "input_tokens": inp,
        "output_tokens": out,
        "cache_write_tokens": cw,
        "cache_read_tokens": cr,
        "total_tokens": inp + out + cw + cr,
    }


def _costs(cost: float | None, priced_calls: int) -> dict:
    """cost_usd and cost_per_call_usd; per call is over priced calls only,
    and None when no call is priced."""
    if cost is None:
        return {"cost_usd": None, "cost_per_call_usd": None}
    return {
        "cost_usd": round(cost, _COST_DIGITS),
        "cost_per_call_usd": round(cost / priced_calls, _COST_DIGITS) if priced_calls else None,
    }


def usage_rows(usage: dict[str, dict], period: str | None = None,
               group: str = "period") -> list[dict]:
    """One dict per model, sorted by model ID, with the documented columns.

    `group` names the key `period` is written under ("period" or "tag").
    """
    rows = []
    for key, stats in sorted(usage.items()):
        model_id = model_id_of(key, stats)
        cost, known = model_cost(model_id, stats)
        row = {group: None if period is UNTAGGED else period} if period is not None else {}
        row["model_id"] = model_id
        row["model"] = lookup(model_id, prefer_global=stats.get("is_global", False),
                              region=stats.get("region")).display_name
        row.update(_counts(stats))
        row.update(_costs(cost if known else None, stats["calls"]))
        row["price_known"] = known
        for extra in ("account", "region"):
            if extra in stats:
                row[extra] = stats[extra]
        rows.append(row)
    return rows


def _group(by: str | None) -> str:
    return "tag" if parse_by(by)[0] == "tag" else "period"


def build_rows(usage: dict[str, dict], periods: dict[str, dict[str, dict]] | None,
               by: str | None = None) -> list[dict]:
    if periods is None:
        return usage_rows(usage)
    group = _group(by)
    # Tag groups come in their own order; periods are sorted chronologically.
    ordered = list(periods.items()) if group == "tag" else sorted(
        periods.items(), key=lambda item: period_sort_key(item[0]))
    return [row for period, u in ordered for row in usage_rows(u, period, group)]


def _total(usage: dict[str, dict]) -> dict:
    totals = {k: 0 for k in ("calls", "input_tokens", "output_tokens",
                             "cache_write_tokens", "cache_read_tokens")}
    cost, priced_calls, all_known = 0.0, 0, True
    for key, stats in usage.items():
        for k in totals:
            totals[k] += stats.get(k, 0)
        c, known = model_cost(model_id_of(key, stats), stats)
        if known:
            cost += c
            priced_calls += stats["calls"]
        all_known = all_known and known
    total = _counts(totals)
    total.update(_costs(cost, priced_calls))
    total["price_known"] = all_known
    return total


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000).astimezone().isoformat(timespec="seconds")


def _csv_cell(key: str, value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if key in _COST_KEYS:
        return _fixed(value)
    return value


def to_csv(usage: dict[str, dict], periods: dict[str, dict[str, dict]] | None = None,
           by: str | None = None) -> str:
    columns = ([_group(by)] if periods is not None else []) + COLUMNS
    has_account, has_region = source_columns([usage])
    columns += ["account"] * has_account + ["region"] * has_region
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in build_rows(usage, periods, by):
        writer.writerow({k: _csv_cell(k, v) for k, v in row.items()})
    return buf.getvalue()


def to_json(usage: dict[str, dict], periods: dict[str, dict[str, dict]] | None = None, *,
            label: str, start_ms: int, end_ms: int, by: str | None = None) -> str:
    report = {
        "label": label,
        "start": _iso(start_ms),
        "end": _iso(end_ms),
        "by": by,
        "rows": [_json_costs(row) for row in build_rows(usage, periods, by)],
        "total": _json_costs(_total(usage)),
    }
    return _dumps(report) + "\n"
