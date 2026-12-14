"""Spend thresholds: the global --threshold and per-model --threshold-model.

A breach is a dict, also sent as is in notifications (--notify):

  {"type": "total", "model": None, "cost_usd": 2.5, "threshold_usd": 2.0}
  {"type": "model", "model": "haiku", "cost_usd": 1.2, "threshold_usd": 1.0}

"model" is the pattern given on the command line, and breaches of type "model"
also carry "models": the display names of the models it matched. A pattern
matches a model (case-insensitive) when it is:

  - the normalized model ID, with or without its provider prefix
    (amazon.nova-micro-v1, nova-micro-v1), or its display name (Claude 3 Haiku);
  - a prefix of the ID that ends at a version boundary: the rest of the ID is
    empty or starts with a date (-20250514...), a version (-v1) or ':'.
    So claude-sonnet-4 matches claude-sonnet-4-20250514-v1 but not
    claude-sonnet-4-5-20250929-v1;
  - a glob with * (fnmatch), tried on the ID, the ID without provider and the
    display name: *haiku*, claude-sonnet-4*.

The cost of all matching models (in every account and region) is added up.
Only priced models count, as for --threshold.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from fnmatch import fnmatchcase
import urllib.request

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


_VERSION_BOUNDARY = re.compile(r"(?:$|:|-v\d|-\d{6,})")


def model_matches(pattern: str, model_id: str, stats: dict) -> bool:
    needle = pattern.strip().lower()
    mid = model_id.lower()
    ids = [mid, mid.split(".", 1)[1]] if "." in mid else [mid]
    name = lookup(model_id, prefer_global=stats.get("is_global", False),
                  region=stats.get("region")).display_name.lower()
    if "*" in needle:
        return any(fnmatchcase(candidate, needle) for candidate in (*ids, name))
    if needle == name:
        return True
    return any(candidate.startswith(needle) and _VERSION_BOUNDARY.match(candidate[len(needle):])
               for candidate in ids)


def _matching(usage: dict, pattern: str) -> tuple[float, list[str]]:
    """(cost of the priced models matching pattern, display names of all matches)."""
    total, names = 0.0, set()
    for key, stats in usage.items():
        model_id = model_id_of(key, stats)
        if model_matches(pattern, model_id, stats):
            names.add(lookup(model_id, prefer_global=stats.get("is_global", False),
                             region=stats.get("region")).display_name)
            cost, known = model_cost(model_id, stats)
            if known:
                total += cost
    return total, sorted(names)


def model_spend(usage: dict, pattern: str) -> float:
    """Cost of the priced models matching pattern."""
    return _matching(usage, pattern)[0]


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
        cost, names = _matching(usage, pattern)
        if cost >= limit:
            found.append({"type": "model", "model": pattern, "models": names,
                          "cost_usd": round(cost, 8), "threshold_usd": limit})
    return found


def _what(breach: dict) -> str:
    """'total', or the pattern and the models it matched: 'haiku (Claude 3 Haiku)'."""
    if breach["type"] == "total":
        return "total"
    models = breach.get("models") or []
    return f"{breach['model']} ({', '.join(models)})" if models else breach["model"]


def breach_key(breach: dict) -> tuple:
    return breach["type"], breach["model"]


def print_model_breaches(found: list[dict], out: Console) -> None:
    """One stderr line per per-model breach (the global one keeps its own message)."""
    for b in found:
        if b["type"] == "model":
            out.print(
                f"[bold red]MODEL THRESHOLD EXCEEDED:[/bold red]  {_what(b)}  "
                f"${b['cost_usd']:.4f} >= ${b['threshold_usd']:.2f}"
            )


# --- Notifications (--notify) -------------------------------------------------
# A target is a webhook URL (http or https, receives the payload as a JSON POST)
# or sns:TOPIC_ARN. The payload is
#   {"text", "total_usd", "threshold", "breaches": [...], "label"}
# "text" is one readable line, so Slack and similar webhooks show it as is.

NOTIFY_TIMEOUT_SECONDS = 10
SNS_SUBJECT = "bedrock-lens: spend threshold exceeded"


def check_notify_target(value: str) -> str:
    """Return value if it is a usable --notify target, else raise ValueError."""
    if value.startswith("sns:"):
        parts = value[4:].split(":")
        if len(parts) >= 6 and parts[0] == "arn" and parts[2] == "sns" and parts[3] and parts[5]:
            return value
        raise ValueError(f"Invalid SNS target {value!r}: use sns:arn:aws:sns:REGION:ACCOUNT:TOPIC.")
    if any(c.isspace() for c in value):
        raise ValueError("Invalid webhook URL: it contains whitespace.")
    url = urllib.parse.urlparse(value)
    if url.scheme in ("http", "https") and url.hostname:
        if url.username is not None or url.password is not None or "@" in url.netloc:
            raise ValueError("Invalid webhook URL: user names and passwords in the URL are "
                             "not supported (they would end up in logs).")
        return value
    raise ValueError("Invalid target: use an http(s) webhook URL or sns:TOPIC_ARN.")


def _describe(target: str) -> str:
    """A target without secrets: webhook URLs (Slack, Teams) carry their token in the path."""
    if target.startswith("sns:"):
        return target[4:]
    url = urllib.parse.urlparse(target)
    return f"{url.scheme}://{url.hostname}"


def _failure(exc: Exception) -> str:
    """Why a notification failed, without the exception message (it can echo the URL
    or the response body): the HTTP status, or the exception type."""
    import urllib.error
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    code = getattr(exc, "response", None)
    if isinstance(code, dict) and code.get("Error", {}).get("Code"):
        return code["Error"]["Code"]  # botocore ClientError: AuthorizationError, NotFound, ...
    return type(exc).__name__


PARTIAL_NOTE = "partial data: some regions or accounts could not be read"


def notification(found: list[dict], usage: dict, threshold: float | None, label: str,
                 partial: bool = False) -> dict:
    parts = []
    for b in found:
        parts.append(f"{_what(b)} ${b['cost_usd']:.4f} >= ${b['threshold_usd']:.2f}")
    return {
        "text": f"bedrock-lens: spend threshold exceeded ({label}): " + "; ".join(parts)
                + (f" ({PARTIAL_NOTE})" if partial else ""),
        "total_usd": round(total_cost(usage), 8),
        "threshold": threshold,
        "breaches": found,
        "label": label,
    }


def _post_webhook(url: str, payload: dict) -> None:
    from . import __version__
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json", "User-Agent": f"bedrock-lens/{__version__}"},
    )
    with urllib.request.urlopen(request, timeout=NOTIFY_TIMEOUT_SECONDS) as response:
        response.read()


def _publish_sns(session, arn: str, payload: dict) -> None:
    client = session.client("sns", region_name=arn.split(":")[3])
    # Email and SMS subscribers get the text line, everything else the JSON payload.
    message = {"default": json.dumps(payload), "email": payload["text"], "sms": payload["text"]}
    client.publish(TopicArn=arn, Subject=SNS_SUBJECT, MessageStructure="json",
                   Message=json.dumps(message))


def send_notifications(targets: list[str], payload: dict, session, out: Console) -> None:
    """Send payload to every target. A failure is a warning on `out`, never an error."""
    for target in targets:
        try:
            if target.startswith("sns:"):
                _publish_sns(session, target[4:], payload)
            else:
                _post_webhook(target, payload)
        except Exception as exc:  # noqa: BLE001 - a failed alert must not stop monitoring
            out.print(f"[yellow]Could not send the notification to {_describe(target)}:"
                      f"[/yellow] {_failure(exc)}")
