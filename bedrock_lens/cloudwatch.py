from __future__ import annotations

import json
import re
from datetime import datetime, timezone, timedelta
from typing import Generator

from botocore.exceptions import ClientError

DEFAULT_LOG_GROUP = "/aws/bedrock/model-invocations"
LOG_GROUP = DEFAULT_LOG_GROUP  # kept for backwards compatibility

# CloudWatch Logs retention tops out at 10 years; nothing older can exist.
MAX_SINCE_SECONDS = 3653 * 86400


class LogGroupNotFound(Exception):
    """The invocation log group does not exist in this region."""

    def __init__(self, log_group: str):
        super().__init__(log_group)
        self.log_group = log_group


def get_time_range(period: str) -> tuple[int, int]:
    """Return (start_ms, end_ms) epoch milliseconds for a named period.

    "today" and "yesterday" follow the local timezone, so they match the date
    shown in the table title.
    """
    now = datetime.now().astimezone()
    if period == "today":
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        end = now
    elif period == "yesterday":
        y = now - timedelta(days=1)
        start = y.replace(hour=0, minute=0, second=0, microsecond=0)
        end = y.replace(hour=23, minute=59, second=59, microsecond=999999)
    elif period == "week":
        start = now - timedelta(days=7)
        end = now
    else:
        raise ValueError(f"Unknown period: {period!r}")
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


_SINCE_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_SINCE_RE    = re.compile(r"^(\d+(?:\.\d+)?)\s*([smhd])$")


def parse_since(value: str) -> tuple[int, int]:
    """Parse a duration string (e.g. '30m', '2h', '1d') into (start_ms, end_ms)."""
    m = _SINCE_RE.match(value.strip().lower())
    if not m:
        raise ValueError(
            f"Invalid duration {value!r}. "
            "Use a number followed by s, m, h, or d, e.g. 30m, 2h, 1d."
        )
    seconds = float(m.group(1)) * _SINCE_UNITS[m.group(2)]
    if seconds <= 0:
        raise ValueError(f"Invalid duration {value!r}: it must be greater than zero.")
    if seconds > MAX_SINCE_SECONDS:
        raise ValueError(
            f"Invalid duration {value!r}: the maximum is 3653d "
            "(CloudWatch Logs keeps data for at most 10 years)."
        )
    now     = datetime.now(timezone.utc)
    start   = now - timedelta(seconds=seconds)
    return int(start.timestamp() * 1000), int(now.timestamp() * 1000)


def iter_log_events(
    client, start_ms: int, end_ms: int, log_group: str = DEFAULT_LOG_GROUP,
) -> Generator[dict, None, None]:
    """Yield parsed Bedrock ModelInvocationLog records from CloudWatch.

    Each yielded dict is the raw JSON record with extra '_eventId' and
    '_timestamp' keys added for deduplication in live mode.

    Raises LogGroupNotFound if the log group does not exist.
    """
    kwargs: dict = {
        "logGroupName": log_group,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": 10_000,
    }
    while True:
        try:
            resp = client.filter_log_events(**kwargs)
        except ClientError as exc:
            code = exc.response["Error"]["Code"]
            if code == "ResourceNotFoundException":
                raise LogGroupNotFound(log_group) from exc
            raise

        for event in resp.get("events", []):
            try:
                record = json.loads(event["message"])
            except (json.JSONDecodeError, KeyError):
                continue
            if record.get("schemaType") != "ModelInvocationLog":
                continue
            record["_eventId"] = event.get("eventId", "")
            record["_ingestionTime"] = event.get("ingestionTime", 0)
            record["_timestamp"] = event.get("timestamp", 0)
            yield record

        token = resp.get("nextToken")
        if not token:
            break
        kwargs["nextToken"] = token


def log_group_from_config(config: dict | None) -> str | None:
    """Log group name from a Bedrock loggingConfig, or None if CloudWatch delivery is off."""
    return ((config or {}).get("cloudWatchConfig") or {}).get("logGroupName") or None


def normalize_model_id(model_id: str) -> str:
    """Normalize model ID so all variants of the same model merge into one row.

    Strips full ARNs down to the model/profile ID, then removes any
    cross-region geographic prefix (us., eu., ap., …).  The prefix list is
    fetched dynamically from list_inference_profiles() at startup via
    pricing.get_cross_region_prefixes(), so it stays current without code
    changes when AWS adds new geographic regions.
    """
    from .pricing import get_cross_region_prefixes  # late import avoids circular dep

    if model_id.startswith("arn:"):
        model_id = model_id.split("/")[-1]
    for prefix in get_cross_region_prefixes():
        if model_id.startswith(prefix):
            model_id = model_id[len(prefix):]
            break
    return re.sub(r':\d+$', '', model_id)  # strip version suffix e.g. :0, :1


def aggregate(records, into: dict[str, dict] | None = None) -> dict[str, dict]:
    """Sum token counts and call counts keyed by normalized modelId.

    Pass `into` to merge results into an existing usage dict (live mode).
    """
    usage: dict[str, dict] = into if into is not None else {}
    for r in records:
        raw_id    = r.get("modelId", "unknown")
        is_global = raw_id.lower().startswith("global.")
        model     = normalize_model_id(raw_id)
        inp_data  = r.get("input") or {}
        inp = inp_data.get("inputTokenCount")           or 0
        cw  = inp_data.get("cacheWriteInputTokenCount") or 0
        cr  = inp_data.get("cacheReadInputTokenCount")  or 0
        out = (r.get("output") or {}).get("outputTokenCount") or 0
        if model not in usage:
            usage[model] = {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_write_tokens": 0,
                "cache_read_tokens": 0,
                "is_global": False,
            }
        usage[model]["calls"]              += 1
        usage[model]["input_tokens"]       += inp
        usage[model]["output_tokens"]      += out
        usage[model]["cache_write_tokens"] += cw
        usage[model]["cache_read_tokens"]  += cr
        usage[model]["is_global"]           = usage[model]["is_global"] or is_global
    return usage


PERIOD_FORMATS = {"day": "%Y-%m-%d", "hour": "%Y-%m-%d %H:00"}


def record_timestamp_ms(record: dict) -> int:
    """Event time of a record in epoch ms (CloudWatch event time, else the record's own)."""
    ts = record.get("_timestamp") or 0
    if ts:
        return int(ts)
    raw = record.get("timestamp")
    if isinstance(raw, str) and raw:
        try:
            return int(datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp() * 1000)
        except ValueError:
            pass
    return 0


def period_key(ts_ms: int, by: str) -> str:
    """Local day ('2026-12-14') or hour ('2026-12-14 09:00') containing ts_ms."""
    return datetime.fromtimestamp(ts_ms / 1000).strftime(PERIOD_FORMATS[by])


def aggregate_by_period(records, by: str) -> dict[str, dict[str, dict]]:
    """Like aggregate(), but split into local days or hours: {period: usage}."""
    grouped: dict[str, list] = {}
    for r in records:
        grouped.setdefault(period_key(record_timestamp_ms(r), by), []).append(r)
    return {key: aggregate(rs) for key, rs in sorted(grouped.items())}
