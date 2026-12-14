"""Logs Insights path for long ranges (#12)."""
import json
from datetime import datetime, timezone

import pytest
from botocore.stub import ANY

from bedrock_lens import cloudwatch as cw

DAY = 24 * 3_600_000
START = 1_764_547_200_000  # 2025-12-01 00:00:00 UTC
END = START + 7 * DAY
GROUP = "/aws/bedrock/model-invocations"


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(cw, "_sleep", lambda s: None)


def _record(model, inp, out=0, cw_=0, cr=0):
    return {"schemaType": "ModelInvocationLog", "modelId": model,
            "input": {"inputTokenCount": inp, "cacheWriteInputTokenCount": cw_,
                      "cacheReadInputTokenCount": cr},
            "output": {"outputTokenCount": out}}


# (timestamp ms, record): a mix of models, global profiles, caching and noise.
EVENTS = [
    (START + 1_000, _record("eu.amazon.nova-micro-v1:0", 100, 20)),
    (START + DAY + 5, _record("amazon.nova-micro-v1:0", 50, 10)),
    (START + 2 * DAY, _record("global.anthropic.claude-sonnet-4-5-20250929-v1:0", 1000, 200, 300, 400)),
    (START + 3 * DAY + 999, _record("amazon.titan-embed-text-v2:0", 7)),
    (START + 4 * DAY, {"schemaType": "SomethingElse", "modelId": "x"}),
    (END - 1, _record("anthropic.claude-sonnet-4-5-20250929-v1:0", 3, 4)),
]


def _filter_event(i, ts, record):
    return {"eventId": f"e{i}", "timestamp": ts, "ingestionTime": ts, "message": json.dumps(record)}


def _insights_row(i, ts, record):
    stamp = datetime.fromtimestamp(ts / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    return [{"field": "@timestamp", "value": stamp},
            {"field": "@message", "value": json.dumps(record)},
            {"field": "@ptr", "value": f"ptr{i}"}]


def _expect_query(stub, rows, start_s=ANY, end_s=ANY, query_id="q1"):
    stub.add_response("start_query", {"queryId": query_id}, {
        "logGroupName": GROUP, "startTime": start_s, "endTime": end_s,
        "queryString": cw.INSIGHTS_QUERY})
    stub.add_response("get_query_results", {"status": "Running", "results": []}, {"queryId": query_id})
    stub.add_response("get_query_results", {"status": "Complete", "results": rows}, {"queryId": query_id})


def _expect_filter(stub, events):
    stub.add_response("filter_log_events", {"events": events}, {
        "logGroupName": GROUP, "startTime": ANY, "endTime": ANY, "limit": 10_000})


def test_both_paths_aggregate_identically(stubbed):
    logs, stub = stubbed("logs")
    _expect_query(stub, [_insights_row(i, ts, r) for i, (ts, r) in enumerate(EVENTS)],
                  START // 1000, END // 1000)
    via_insights = cw.fetch_log_records(logs, START, END, GROUP)

    logs2, stub2 = stubbed("logs")
    _expect_filter(stub2, [_filter_event(i, ts, r) for i, (ts, r) in enumerate(EVENTS)])
    via_filter = list(cw.iter_log_events(logs2, START, END, GROUP))

    assert len(via_insights) == len(via_filter) == 5
    assert cw.aggregate(via_insights) == cw.aggregate(via_filter)
    assert cw.aggregate_by_period(via_insights, "day") == cw.aggregate_by_period(via_filter, "day")
    assert sorted(r["_timestamp"] for r in via_insights) == sorted(r["_timestamp"] for r in via_filter)


def test_short_ranges_use_filter_log_events(stubbed):
    logs, stub = stubbed("logs")
    _expect_filter(stub, [_filter_event(1, START, _record("amazon.nova-micro-v1:0", 1))])
    assert len(cw.fetch_log_records(logs, START, START + DAY, GROUP)) == 1


@pytest.mark.parametrize("code", ["AccessDeniedException", "LimitExceededException"])
def test_falls_back_to_filter_log_events_on_error(stubbed, code):
    logs, stub = stubbed("logs")
    stub.add_client_error("start_query", code)
    _expect_filter(stub, [_filter_event(1, START, _record("amazon.nova-micro-v1:0", 1))])
    reasons = []
    records = cw.fetch_log_records(logs, START, END, GROUP, on_fallback=reasons.append)
    assert len(records) == 1 and reasons == [code]


def test_falls_back_when_the_query_fails(stubbed):
    logs, stub = stubbed("logs")
    stub.add_response("start_query", {"queryId": "q1"})
    stub.add_response("get_query_results", {"status": "Failed", "results": []})
    _expect_filter(stub, [])
    reasons = []
    assert cw.fetch_log_records(logs, START, END, GROUP, on_fallback=reasons.append) == []
    assert reasons == ["query Failed"]


def test_missing_log_group_is_still_reported(stubbed):
    logs, stub = stubbed("logs")
    stub.add_client_error("start_query", "ResourceNotFoundException")
    stub.add_client_error("filter_log_events", "ResourceNotFoundException")
    reasons = []
    with pytest.raises(cw.LogGroupNotFound):
        cw.fetch_log_records(logs, START, END, GROUP, on_fallback=reasons.append)
    assert reasons == []


def test_full_result_pages_split_the_range(stubbed, monkeypatch):
    monkeypatch.setattr(cw, "INSIGHTS_ROW_LIMIT", 2)
    logs, stub = stubbed("logs")
    a, b, c = EVENTS[0], EVENTS[2], EVENTS[5]  # left quarter, second quarter, right half
    mid = (START + END) // 2
    rows = [_insights_row(i, ts, r) for i, (ts, r) in enumerate((a, b, c))]
    _expect_query(stub, rows[:2], START // 1000, END // 1000, "full")      # hit the limit
    _expect_query(stub, rows[:2], START // 1000, -(-mid // 1000), "left")  # still at the limit
    left_mid = (START + mid) // 2
    _expect_query(stub, rows[:1], START // 1000, -(-left_mid // 1000), "ll")
    _expect_query(stub, rows[1:2], (left_mid + 1) // 1000, -(-mid // 1000), "lr")
    _expect_query(stub, rows[2:], (mid + 1) // 1000, END // 1000, "right")
    records = cw.fetch_log_records(logs, START, END, GROUP)
    assert sorted(r["_timestamp"] for r in records) == [a[0], b[0], c[0]]


def test_rows_outside_the_ms_range_are_dropped(stubbed):
    # Insights works in whole seconds, so it can return events just outside the range.
    logs, stub = stubbed("logs")
    start, end = START + 500, END - 500
    rows = [_insights_row(1, START + 100, _record("amazon.nova-micro-v1:0", 1)),
            _insights_row(2, START + 600, _record("amazon.nova-micro-v1:0", 2)),
            _insights_row(3, END - 100, _record("amazon.nova-micro-v1:0", 4))]
    _expect_query(stub, rows, START // 1000, END // 1000)
    records = cw.fetch_log_records(logs, start, end, GROUP)
    assert [r["input"]["inputTokenCount"] for r in records] == [2]


def test_dense_second_falls_back_to_filter_log_events(stubbed, monkeypatch):
    monkeypatch.setattr(cw, "INSIGHTS_ROW_LIMIT", 1)
    monkeypatch.setattr(cw, "INSIGHTS_MIN_RANGE_MS", 0)
    logs, stub = stubbed("logs")
    row = _insights_row(1, START, _record("amazon.nova-micro-v1:0", 1))
    _expect_query(stub, [row], START // 1000, START // 1000 + 1)
    _expect_filter(stub, [_filter_event(1, START, _record("amazon.nova-micro-v1:0", 1)),
                          _filter_event(2, START, _record("amazon.nova-micro-v1:0", 1))])
    assert len(cw.fetch_log_records(logs, START, START + 1000, GROUP)) == 2


def test_ctrl_c_while_polling_stops_the_query(stubbed, monkeypatch):
    logs, stub = stubbed("logs")
    stub.add_response("start_query", {"queryId": "q1"})
    stub.add_response("get_query_results", {"status": "Running", "results": []}, {"queryId": "q1"})
    stub.add_response("stop_query", {"success": True}, {"queryId": "q1"})

    def interrupt(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(cw, "_sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        cw.fetch_log_records(logs, START, END, GROUP)
