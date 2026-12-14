import json
from datetime import datetime, timezone

import pytest

from bedrock_lens import cloudwatch as cw


def test_parse_since_valid():
    start, end = cw.parse_since("2h")
    assert end - start == 2 * 3600 * 1000


@pytest.mark.parametrize("value", ["0m", "0s", "0.0h", "99999d", "abc", "5w", ""])
def test_parse_since_rejects_bad_values(value):
    with pytest.raises(ValueError):
        cw.parse_since(value)


def test_today_starts_at_local_midnight():
    start, end = cw.get_time_range("today")
    local_start = datetime.fromtimestamp(start / 1000)
    assert (local_start.hour, local_start.minute, local_start.second) == (0, 0, 0)
    assert local_start.date() == datetime.now().date()
    assert end > start


def test_yesterday_is_the_previous_local_day():
    start, end = cw.get_time_range("yesterday")
    s, e = datetime.fromtimestamp(start / 1000), datetime.fromtimestamp(end / 1000)
    assert s.date() == e.date()
    assert (datetime.now().date() - s.date()).days == 1


def _event(i, record):
    return {"eventId": f"e{i}", "timestamp": 1000 + i, "ingestionTime": 2000 + i,
            "message": json.dumps(record)}


def _invocation(model, inp, out=None):
    rec = {"schemaType": "ModelInvocationLog", "modelId": model,
           "input": {"inputTokenCount": inp}}
    if out is not None:
        rec["output"] = {"outputTokenCount": out}
    return rec


def test_iter_log_events_paginates_and_filters(stubbed):
    logs, stub = stubbed("logs")
    base = {"logGroupName": "/custom/group", "startTime": 1, "endTime": 2, "limit": 10_000}
    stub.add_response("filter_log_events", {
        "events": [_event(1, _invocation("amazon.nova-micro-v1:0", 6, 4)),
                   {"eventId": "junk", "message": "not json"},
                   _event(2, {"schemaType": "SomethingElse"})],
        "nextToken": "t1",
    }, base)
    stub.add_response("filter_log_events", {
        "events": [_event(3, _invocation("amazon.titan-embed-text-v2:0", 5))],
    }, {**base, "nextToken": "t1"})

    records = list(cw.iter_log_events(logs, 1, 2, "/custom/group"))
    assert [r["_eventId"] for r in records] == ["e1", "e3"]
    assert records[0]["_timestamp"] == 1001


def test_missing_log_group_is_reported_not_silent(stubbed):
    logs, stub = stubbed("logs")
    stub.add_client_error("filter_log_events", "ResourceNotFoundException")
    with pytest.raises(cw.LogGroupNotFound) as exc:
        list(cw.iter_log_events(logs, 1, 2, "/nope"))
    assert exc.value.log_group == "/nope"


def test_aggregate_counts_embeddings_without_output():
    usage = cw.aggregate([
        _invocation("amazon.titan-embed-text-v2:0", 5),
        _invocation("amazon.titan-embed-text-v2:0", 7),
        _invocation("eu.amazon.nova-micro-v1:0", 6, 4),
    ])
    emb = usage["amazon.titan-embed-text-v2"]
    assert (emb["calls"], emb["input_tokens"], emb["output_tokens"]) == (2, 12, 0)
    assert usage["amazon.nova-micro-v1"]["output_tokens"] == 4


def test_log_group_from_config():
    assert cw.log_group_from_config(None) is None
    assert cw.log_group_from_config({}) is None
    assert cw.log_group_from_config({"cloudWatchConfig": {"logGroupName": "g"}}) == "g"


def test_aggregate_by_period_uses_local_time():
    def at(*args):
        rec = _invocation("amazon.nova-micro-v1:0", 1, 1)
        rec["_timestamp"] = int(datetime(*args).timestamp() * 1000)
        return rec

    records = [at(2026, 12, 1, 23, 30), at(2026, 12, 2, 0, 30), at(2026, 12, 2, 0, 45)]
    by_day = cw.aggregate_by_period(records, "day")
    assert list(by_day) == ["2026-12-01", "2026-12-02"]
    assert by_day["2026-12-02"]["amazon.nova-micro-v1"]["calls"] == 2
    by_hour = cw.aggregate_by_period(records, "hour")
    assert list(by_hour) == ["2026-12-01 23:00", "2026-12-02 00:00"]


def test_by_hour_keeps_the_repeated_hour_apart_when_clocks_go_back(paris):
    # 2026-10-25 in Paris: 02:00-03:00 happens twice, at 00:xx and 01:xx UTC.
    def at_utc(hour, minute):
        rec = _invocation("amazon.nova-micro-v1:0", 1, 1)
        rec["_timestamp"] = int(datetime(2026, 10, 25, hour, minute, tzinfo=timezone.utc).timestamp() * 1000)
        return rec

    records = [at_utc(1, 30), at_utc(0, 30), at_utc(0, 45), at_utc(2, 5), at_utc(23, 59)]
    records[-1]["_timestamp"] -= 86_400_000  # 2026-10-24 23:59 UTC = 2026-10-25 01:59 +02:00
    by_hour = cw.aggregate_by_period(records, "hour")
    assert list(by_hour) == ["2026-10-25 01:00", "2026-10-25 02:00 +02:00",
                             "2026-10-25 02:00 +01:00", "2026-10-25 03:00"]
    assert by_hour["2026-10-25 02:00 +02:00"]["amazon.nova-micro-v1"]["calls"] == 2
    assert by_hour["2026-10-25 02:00 +01:00"]["amazon.nova-micro-v1"]["calls"] == 1
    # Days stay local dates: all five calls are on the 25th in Paris.
    by_day = cw.aggregate_by_period(records, "day")
    assert list(by_day) == ["2026-10-25"]
    assert by_day["2026-10-25"]["amazon.nova-micro-v1"]["calls"] == 5


def test_record_timestamp_falls_back_to_the_record_time():
    assert cw.record_timestamp_ms({"timestamp": "1970-01-01T00:00:01Z"}) == 1000
    assert cw.record_timestamp_ms({"_timestamp": 5, "timestamp": "1970-01-01T00:00:01Z"}) == 5
