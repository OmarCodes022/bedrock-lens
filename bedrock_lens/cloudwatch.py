from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone, timedelta
from typing import Callable, Generator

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
            record = _parse_event(event)
            if record is not None:
                yield record

        token = resp.get("nextToken")
        if not token:
            break
        kwargs["nextToken"] = token


def _parse_event(event: dict) -> dict | None:
    """Parsed ModelInvocationLog record from a filter_log_events event, or None."""
    try:
        record = json.loads(event["message"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    if not isinstance(record, dict) or record.get("schemaType") != "ModelInvocationLog":
        return None
    record["_eventId"] = event.get("eventId", "")
    record["_ingestionTime"] = event.get("ingestionTime", 0)
    record["_timestamp"] = event.get("timestamp", 0)
    return record


# --- Logs Insights (#12) ----------------------------------------------------
# filter_log_events scans every event in the range, which takes tens of
# seconds for weeks of logs. Logs Insights is much faster there, so ranges
# longer than a day use it, falling back to filter_log_events when it is not
# allowed (logs:StartQuery, logs:GetQueryResults) or fails.

INSIGHTS_MIN_RANGE_MS = 24 * 3_600_000  # use Insights only for ranges longer than this
INSIGHTS_ROW_LIMIT    = 10_000          # most rows one Insights query can return
INSIGHTS_QUERY = (
    "fields @timestamp, @message\n"
    '| filter schemaType = "ModelInvocationLog"\n'
    f"| limit {INSIGHTS_ROW_LIMIT}"
)
_INSIGHTS_POLL_SECONDS   = 1.0
_INSIGHTS_TIMEOUT_SECONDS = 300
_sleep = time.sleep  # replaced in tests


class InsightsUnavailable(Exception):
    """Logs Insights could not answer; the caller falls back to filter_log_events."""


def _insights_ts_ms(value: str) -> int:
    """'2026-12-14 09:30:00.123' (UTC, as Insights returns @timestamp) -> epoch ms."""
    dt = datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
    return int(round(dt.timestamp() * 1000))


def _stop_query(client, query_id: str) -> None:
    """Best-effort stop_query, so an abandoned query stops scanning (and billing)."""
    try:
        client.stop_query(queryId=query_id)
    except Exception:  # noqa: BLE001 - already failing or interrupted; never mask that
        pass


def _run_insights_query(client, log_group: str, start_ms: int, end_ms: int) -> list[list[dict]]:
    try:
        query_id = client.start_query(
            logGroupName=log_group,
            startTime=start_ms // 1000,     # Insights works in whole seconds;
            endTime=-(-end_ms // 1000),     # results are trimmed to the ms range later
            queryString=INSIGHTS_QUERY,
        )["queryId"]
    except ClientError as exc:
        raise InsightsUnavailable(exc.response["Error"]["Code"]) from exc

    deadline = time.monotonic() + _INSIGHTS_TIMEOUT_SECONDS
    try:
        while True:
            resp = client.get_query_results(queryId=query_id)
            status = resp.get("status")
            if status == "Complete":
                return resp.get("results", [])
            if status not in ("Scheduled", "Running"):
                raise InsightsUnavailable(f"query {status or 'failed'}")
            if time.monotonic() > deadline:
                _stop_query(client, query_id)
                raise InsightsUnavailable("query timed out")
            _sleep(_INSIGHTS_POLL_SECONDS)
    except InsightsUnavailable:
        raise
    except BaseException as exc:
        # Ctrl+C (KeyboardInterrupt) or a failed poll: stop the query before
        # re-raising, or it keeps running in CloudWatch.
        _stop_query(client, query_id)
        if isinstance(exc, ClientError):
            raise InsightsUnavailable(exc.response["Error"]["Code"]) from exc
        raise


def _insights_records(client, start_ms: int, end_ms: int, log_group: str) -> list[dict]:
    rows = _run_insights_query(client, log_group, start_ms, end_ms)
    if len(rows) >= INSIGHTS_ROW_LIMIT:
        # Possibly truncated: split the range in two and query each half.
        if end_ms - start_ms < 2000:
            # Too dense to split at Insights' one-second resolution.
            return list(iter_log_events(client, start_ms, end_ms, log_group))
        mid = (start_ms + end_ms) // 2
        return (_insights_records(client, start_ms, mid, log_group)
                + _insights_records(client, mid + 1, end_ms, log_group))

    records = []
    for row in rows:
        fields = {f.get("field"): f.get("value") for f in row}
        try:
            ts = _insights_ts_ms(fields.get("@timestamp") or "")
        except ValueError:
            continue
        if not start_ms <= ts <= end_ms:
            continue
        record = _parse_event({"message": fields.get("@message"), "eventId": fields.get("@ptr", ""),
                               "timestamp": ts})
        if record is not None:
            records.append(record)
    return records


def fetch_log_records(
    client, start_ms: int, end_ms: int, log_group: str = DEFAULT_LOG_GROUP,
    on_fallback: Callable[[str], None] | None = None,
) -> list[dict]:
    """All ModelInvocationLog records in [start_ms, end_ms], for one-shot views.

    Ranges longer than a day go through Logs Insights; shorter ones, and any
    range where Insights is denied or fails, use filter_log_events. Both paths
    return the same records. on_fallback(reason) is called when Insights was
    tried but could not be used.

    Raises LogGroupNotFound if the log group does not exist.
    """
    if end_ms - start_ms > INSIGHTS_MIN_RANGE_MS:
        try:
            return _insights_records(client, start_ms, end_ms, log_group)
        except InsightsUnavailable as exc:
            if on_fallback and str(exc) != "ResourceNotFoundException":
                on_fallback(str(exc))
    return list(iter_log_events(client, start_ms, end_ms, log_group))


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

    Records tagged with '_account' or '_region' (multi-account or multi-region
    runs) are keyed by (account, region, model ID) instead, and their stats
    carry 'model_id', 'account' and 'region'. Use model_id_of() to read the
    model ID back from either kind of key.

    Pass `into` to merge results into an existing usage dict (live mode).
    """
    usage: dict = into if into is not None else {}
    for r in records:
        raw_id    = r.get("modelId", "unknown")
        is_global = raw_id.lower().startswith("global.")
        model     = normalize_model_id(raw_id)
        inp_data  = r.get("input") or {}
        inp = inp_data.get("inputTokenCount")           or 0
        cw  = inp_data.get("cacheWriteInputTokenCount") or 0
        cr  = inp_data.get("cacheReadInputTokenCount")  or 0
        out = (r.get("output") or {}).get("outputTokenCount") or 0
        account, region = r.get("_account"), r.get("_region")
        key = model if account is None and region is None else (account or "", region or "", model)
        if key not in usage:
            usage[key] = {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_write_tokens": 0,
                "cache_read_tokens": 0,
                "is_global": False,
            }
            if isinstance(key, tuple):
                usage[key]["model_id"] = model
                if account is not None:
                    usage[key]["account"] = account
                if region is not None:
                    usage[key]["region"] = region
        usage[key]["calls"]              += 1
        usage[key]["input_tokens"]       += inp
        usage[key]["output_tokens"]      += out
        usage[key]["cache_write_tokens"] += cw
        usage[key]["cache_read_tokens"]  += cr
        usage[key]["is_global"]           = usage[key]["is_global"] or is_global
    return usage


def model_id_of(key, stats: dict) -> str:
    """The normalized model ID of a usage entry, whatever its key."""
    return stats.get("model_id", key)


class _Untagged:
    """Group key of calls without the tag. It is not a string, so a real tag
    value that happens to read "(untagged)" or "(none)" stays a separate group."""

    def __str__(self) -> str:
        return "(untagged)"

    __repr__ = __str__


UNTAGGED = _Untagged()
NO_TAG = UNTAGGED  # kept as an alias


def parse_by(value: str | None) -> tuple[str | None, str | None]:
    """'day' -> ('day', None), 'tag:app' -> ('tag', 'app'), None -> (None, None).

    Raises ValueError for anything else.
    """
    if value is None:
        return None, None
    if value in PERIOD_FORMATS:
        return value, None
    if value.startswith("tag:") and value[4:].strip():
        return "tag", value[4:].strip()
    raise ValueError(f"Invalid value {value!r}: use day, hour or tag:KEY (for example tag:app).")


def tag_value(record: dict, key: str) -> "str | _Untagged":
    """The requestMetadata value for `key` in a record, or UNTAGGED when it has none.

    Callers set requestMetadata per call (Converse requestMetadata field or the
    X-Amzn-Bedrock-Request-Metadata header); Bedrock logs it at the top level of
    the invocation log record. Records without it, or with something else than
    an object there, count as UNTAGGED.
    """
    metadata = record.get("requestMetadata")
    if not isinstance(metadata, dict):
        return UNTAGGED
    value = metadata.get(key)
    if value is None or str(value).strip() == "":
        return UNTAGGED
    return str(value)


def aggregate_by_tag(records, key: str) -> dict[str, dict]:
    """Like aggregate(), split by the requestMetadata value for `key`:
    {value: usage}, sorted by value with UNTAGGED last."""
    grouped: dict[str, list] = {}
    for r in records:
        grouped.setdefault(tag_value(r, key), []).append(r)
    order = sorted(grouped, key=lambda v: (v is UNTAGGED, "" if v is UNTAGGED else v))
    return {v: aggregate(grouped[v]) for v in order}


def aggregate_grouped(records, by: str) -> dict[str, dict]:
    """aggregate_by_period for day/hour, aggregate_by_tag for tag:KEY."""
    kind, key = parse_by(by)
    if kind == "tag":
        return aggregate_by_tag(records, key)
    return aggregate_by_period(records, kind)


PERIOD_FORMATS = {"day": "%Y-%m-%d", "hour": "%Y-%m-%d %H:%M"}
HOUR_MS = 3_600_000


def hour_bucket(ts_ms: int) -> int:
    """The UTC hour containing ts_ms (hours since the epoch).

    Hours are bucketed in UTC, never by local wall-clock time: when clocks go
    back, the repeated local hour is two real hours and must stay two buckets.
    """
    return ts_ms // HOUR_MS


def hour_labels(buckets) -> dict[int, str]:
    """Local display label for each UTC hour bucket: '2026-12-14 09:00'.

    When two buckets share a local label (the repeated hour when clocks go
    back), both get their UTC offset appended: '2026-10-25 02:00 +02:00'.
    """
    local = {b: datetime.fromtimestamp(b * HOUR_MS / 1000).astimezone() for b in buckets}
    labels = {b: dt.strftime(PERIOD_FORMATS["hour"]) for b, dt in local.items()}
    counts: dict[str, int] = {}
    for label in labels.values():
        counts[label] = counts.get(label, 0) + 1
    for b, dt in local.items():
        if counts[labels[b]] > 1:
            offset = dt.strftime("%z")
            labels[b] = f"{labels[b]} {offset[:3]}:{offset[3:]}"
    return labels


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


def period_sort_key(label: str) -> tuple[str, int]:
    """Chronological sort key for day and hour labels.

    Plain labels sort as text. Of two hours sharing a local label, the one with
    the larger UTC offset came first (clocks go back, the offset goes down).
    """
    base, _, offset = label.partition(" +") if " +" in label else label.partition(" -")
    if not offset:
        return label, 0
    sign = 1 if " +" in label else -1
    hours, _, minutes = offset.partition(":")
    return base, -sign * (int(hours) * 60 + int(minutes or 0))


def period_key(ts_ms: int, by: str) -> str:
    """Local day ('2026-12-14') or hour ('2026-12-14 09:00') containing ts_ms.

    For grouping hours use aggregate_by_period, which also tells apart the two
    real hours that share a local label when clocks go back.
    """
    if by == "hour":
        return hour_labels([hour_bucket(ts_ms)])[hour_bucket(ts_ms)]
    return datetime.fromtimestamp(ts_ms / 1000).strftime(PERIOD_FORMATS[by])


def aggregate_by_period(records, by: str) -> dict[str, dict[str, dict]]:
    """Like aggregate(), but split into local days or hours: {period label: usage},
    in chronological order.

    Days are local dates. Hours are UTC hours labelled in local time, so the
    repeated hour when clocks go back stays two rows (see hour_labels).
    """
    if by == "hour":
        buckets: dict[int, list] = {}
        for r in records:
            buckets.setdefault(hour_bucket(record_timestamp_ms(r)), []).append(r)
        labels = hour_labels(buckets)
        return {labels[b]: aggregate(buckets[b]) for b in sorted(buckets)}
    grouped: dict[str, list] = {}
    for r in records:
        grouped.setdefault(period_key(record_timestamp_ms(r), by), []).append(r)
    return {key: aggregate(rs) for key, rs in sorted(grouped.items())}
