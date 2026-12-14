"""Spend thresholds: the global --threshold and per-model --threshold-model.

A breach is a dict, also sent as is in notifications:

  {"type": "total", "model": None, "cost_usd": 2.5, "threshold_usd": 2.0}
  {"type": "model", "model": "haiku", "cost_usd": 1.2, "threshold_usd": 1.0}

"model" is the pattern given on the command line. It matches a model when it is
a case-insensitive substring of the model ID or of its display name, and the
cost of all matching models (in every account and region) is added up. Only
priced models count, as for --threshold.
"""

from __future__ import annotations

from rich.console import Console

from .cloudwatch import model_id_of
from .display import model_cost, total_cost
from .pricing import lookup


def parse_model_threshold(value: str) -> tuple[str, float]:
    """'claude-haiku=1.50' -> ('claude-haiku', 1.5). Raises ValueError when malformed."""
    model, sep, amount = value.rpartition("=")
    model = model.strip()
    if not sep or not model:
        raise ValueError(f"Invalid value {value!r}: use MODEL=USD, for example claude-haiku=1.50.")
    try:
        usd = float(amount)
    except ValueError:
        raise ValueError(f"Invalid amount in {value!r}: {amount!r} is not a number.") from None
    if usd < 0:
        raise ValueError(f"Invalid amount in {value!r}: it must not be negative.")
    return model, usd


def model_matches(pattern: str, model_id: str, stats: dict) -> bool:
    needle = pattern.lower()
    name = lookup(model_id, prefer_global=stats.get("is_global", False),
                  region=stats.get("region")).display_name
    return needle in model_id.lower() or needle in name.lower()


def model_spend(usage: dict, pattern: str) -> float:
    """Cost of the priced models matching pattern."""
    total = 0.0
    for key, stats in usage.items():
        model_id = model_id_of(key, stats)
        if model_matches(pattern, model_id, stats):
            cost, known = model_cost(model_id, stats)
            if known:
                total += cost
    return total


def breaches(usage: dict, threshold: float | None,
             model_thresholds: list[tuple[str, float]] | None) -> list[dict]:
    """Every threshold the usage has reached, the global one first."""
    found = []
    if threshold is not None:
        cost = total_cost(usage)
        if cost >= threshold:
            found.append({"type": "total", "model": None, "cost_usd": round(cost, 8),
                          "threshold_usd": threshold})
    for pattern, limit in model_thresholds or []:
        cost = model_spend(usage, pattern)
        if cost >= limit:
            found.append({"type": "model", "model": pattern, "cost_usd": round(cost, 8),
                          "threshold_usd": limit})
    return found


def breach_key(breach: dict) -> tuple:
    return breach["type"], breach["model"]


def print_model_breaches(found: list[dict], out: Console) -> None:
    """One stderr line per per-model breach (the global one keeps its own message)."""
    for b in found:
        if b["type"] == "model":
            out.print(
                f"[bold red]MODEL THRESHOLD EXCEEDED:[/bold red]  {b['model']}  "
                f"${b['cost_usd']:.4f} >= ${b['threshold_usd']:.2f}"
            )
