import json
from datetime import datetime, timezone

import pytest
from botocore.stub import ANY
from click.testing import CliRunner

from bedrock_lens import cli, runner
from conftest import NOVA, FakeSession


def ms(*args) -> int:
    """Epoch ms for a local datetime."""
    return int(datetime(*args).timestamp() * 1000)


def event(i, ts, model=NOVA, inp=1_000_000, out=0):
    record = {"schemaType": "ModelInvocationLog", "modelId": model,
              "input": {"inputTokenCount": inp}, "output": {"outputTokenCount": out}}
    return {"eventId": f"e{i}", "timestamp": ts, "ingestionTime": ts, "message": json.dumps(record)}


@pytest.fixture
def run(stubbed, priced, monkeypatch):
    """run(args, events) -> CliRunner result, with CloudWatch returning `events`."""
    logs, stub = stubbed("logs")
    monkeypatch.setattr(cli, "make_session", lambda region, profile, out=None: FakeSession(
        logs=logs, bedrock=object(), iam=object()))
    monkeypatch.setattr(runner, "init_pricing", lambda *a, **k: None)
    monkeypatch.setattr(runner, "read_logging_config",
                        lambda bedrock: {"cloudWatchConfig": {"logGroupName": "g"}})
    monkeypatch.setattr(runner, "diagnose", lambda *a, **k: [])

    def invoke(args, events=(), error=None):
        if error:
            stub.add_client_error("filter_log_events", error)
        else:
            stub.add_response("filter_log_events", {"events": list(events)}, {
                "logGroupName": "g", "startTime": ANY, "endTime": ANY, "limit": 10_000})
        return CliRunner(env={"COLUMNS": "200"}).invoke(cli.main, args, catch_exceptions=False)

    invoke.stub = stub
    return invoke


def test_default_table_has_cost_per_call(run):
    result = run(["--since", "1h"], [event(1, ms(2026, 12, 1, 10)), event(2, ms(2026, 12, 1, 11))])
    assert result.exit_code == 0
    assert "Cost/Call" in result.output and "$1.000000" in result.output


def test_by_day_groups_rows_per_local_day(run):
    events = [event(1, ms(2026, 12, 1, 10)), event(2, ms(2026, 12, 1, 23, 59)),
              event(3, ms(2026, 12, 2, 0, 1))]
    result = run(["--since", "1d", "--by", "day"], events)
    assert result.exit_code == 0
    out = result.output
    assert "2026-12-01" in out and "2026-12-02" in out
    assert out.count("subtotal") == 2
    assert out.index("2026-12-01") < out.index("2026-12-02")


def test_by_hour_with_yesterday(run):
    events = [event(1, ms(2026, 12, 1, 10, 5)), event(2, ms(2026, 12, 1, 10, 55)),
              event(3, ms(2026, 12, 1, 11, 0))]
    result = run(["--yesterday", "--by", "hour"], events)
    assert result.exit_code == 0
    assert "2026-12-01 10:00" in result.output and "2026-12-01 11:00" in result.output
    assert result.output.count("subtotal") == 2


def test_by_is_rejected_with_live():
    result = CliRunner().invoke(cli.main, ["--live", "--by", "day", "--region", "eu-west-3"])
    assert result.exit_code == 2 and "--by" in result.output


def test_csv_output_is_clean_and_stable(run):
    events = [event(1, ms(2026, 12, 1, 10), inp=1_000_000, out=500_000),
              event(2, ms(2026, 12, 1, 11), model="acme.mystery-v1:0", inp=10, out=5)]
    result = run(["--since", "1h", "--output", "csv"], events)
    assert result.exit_code == 0
    lines = result.stdout.splitlines()
    assert lines[0] == ("model_id,model,calls,input_tokens,output_tokens,cache_write_tokens,"
                        "cache_read_tokens,total_tokens,cost_usd,cost_per_call_usd,price_known")
    assert lines[1] == "acme.mystery-v1,Mystery,1,10,5,0,0,15,,,false"
    assert lines[2] == "amazon.nova-micro-v1,Nova Micro,1,1000000,500000,0,0,1500000,2.00000000,2.00000000,true"
    assert len(lines) == 3
    assert "Fetching" in result.stderr and "Fetching" not in result.stdout
    assert "\x1b[" not in result.stdout


def test_csv_with_by_has_a_period_column(run):
    events = [event(1, ms(2026, 12, 1, 10)), event(2, ms(2026, 12, 2, 10))]
    result = run(["--since", "1d", "--by", "day", "-o", "csv"], events)
    lines = result.stdout.splitlines()
    assert lines[0].startswith("period,model_id,")
    assert [line.split(",")[0] for line in lines[1:]] == ["2026-12-01", "2026-12-02"]


def test_json_output(run):
    events = [event(1, ms(2026, 12, 1, 10, 5)), event(2, ms(2026, 12, 1, 11, 5), out=1_000_000)]
    result = run(["--since", "1d", "--by", "hour", "--output", "json"], events)
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["by"] == "hour" and data["label"] == "Last 1 days"
    assert [r["period"] for r in data["rows"]] == ["2026-12-01 10:00", "2026-12-01 11:00"]
    assert data["rows"][1]["cost_usd"] == 3.0
    total = data["total"]
    assert (total["calls"], total["cost_usd"], total["cost_per_call_usd"]) == (2, 4.0, 2.0)
    assert total["price_known"] is True
    datetime.fromisoformat(data["start"])


def test_json_output_with_no_invocations(run):
    result = run(["--since", "1h", "-o", "json"], [])
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["rows"] == [] and data["total"]["calls"] == 0
    assert "No Bedrock invocations" in result.stderr


def test_output_errors_go_to_stderr(run):
    result = run(["--since", "1h", "-o", "csv"], error="AccessDeniedException")
    assert result.stdout == ""
    assert "Access denied" in result.stderr


def test_output_is_rejected_with_live():
    result = CliRunner().invoke(cli.main, ["--live", "-o", "json", "--region", "eu-west-3"])
    assert result.exit_code == 2 and "--output" in result.output


@pytest.mark.parametrize("args, code", [
    (["--threshold", "1.5"], 3),
    (["--threshold", "2"], 3),
    (["--threshold", "2.5"], 0),
    (["--threshold", "1", "-o", "json"], 3),
])
def test_threshold_exit_code(run, args, code):
    result = run(["--since", "1h", *args], [event(1, ms(2026, 12, 1, 10), inp=2_000_000)])
    assert result.exit_code == code
    assert ("THRESHOLD EXCEEDED" in result.output) == (code == 3)


def test_threshold_exit_code_differs_from_usage_errors():
    assert runner.EXIT_THRESHOLD_EXCEEDED == 3
    assert runner.EXIT_THRESHOLD_EXCEEDED not in (runner.EXIT_OK, runner.EXIT_ERROR, 2)
    result = CliRunner().invoke(cli.main, ["--help"])
    assert "code 3" in " ".join(result.output.split())


def test_threshold_message_goes_to_stderr_with_output(run):
    result = run(["--since", "1h", "--threshold", "1", "-o", "csv"], [event(1, ms(2026, 12, 1, 10))])
    assert "THRESHOLD" in result.stderr and "THRESHOLD" not in result.stdout


def test_aws_error_exits_with_1(run):
    result = run(["--since", "1h"], error="ResourceNotFoundException")
    assert result.exit_code == 1 and "Log group not found" in result.output


def test_no_invocations_exits_with_0(run):
    result = run(["--since", "1h", "--threshold", "0"], [])
    assert result.exit_code == 0 and "No Bedrock invocations" in result.output


def test_today_shows_burn_rate_line(run, monkeypatch):
    monkeypatch.setattr(runner, "_resolve", lambda period, since, live=False: (
        ms(2026, 12, 1), ms(2026, 12, 1, 12), "Today (2026-12-01)"))
    result = run(["--today"], [event(1, ms(2026, 12, 1, 10), inp=6_000_000)])
    assert result.exit_code == 0
    # $6.00 in 12 hours.
    assert "Burn rate: $0.5000/h so far today, about $12.00 by end of day" in result.output


def test_burn_rate_only_for_today(run):
    result = run(["--since", "1h"], [event(1, ms(2026, 12, 1, 10))])
    assert "Burn rate" not in result.output


def test_live_shows_hourly_sparkline_and_exits_3_on_threshold(run, monkeypatch):
    import time as _time
    now = int(_time.time() * 1000)
    sleeps = iter([None])

    def fake_sleep(_):
        if next(sleeps, "stop") == "stop":
            raise KeyboardInterrupt

    monkeypatch.setattr(runner.time, "sleep", fake_sleep)
    recent = event(2, now - 30_000)
    # Initial load, then one poll that repeats a recent event (overlap window) and brings a new one.
    run.stub.add_response("filter_log_events", {"events": [event(1, now - 2 * 3_600_000), recent]})
    run.stub.add_response("filter_log_events", {"events": [recent, event(3, now)]})
    result = CliRunner(env={"COLUMNS": "200"}).invoke(
        cli.main, ["--since", "3h", "--live", "--threshold", "2.5"], catch_exceptions=False)
    assert result.exit_code == 3
    assert "Hourly spend" in result.output
    assert "THRESHOLD EXCEEDED:  $3.0000" in result.output  # the repeated event counted once


def test_long_ranges_use_logs_insights(run, monkeypatch):
    from bedrock_lens import cloudwatch
    monkeypatch.setattr(cloudwatch, "_sleep", lambda s: None)
    now = int(datetime.now().timestamp() * 1000)
    ev = event(1, now - 3_600_000, inp=2_000_000)
    stamp = datetime.fromtimestamp(ev["timestamp"] / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    run.stub.add_response("start_query", {"queryId": "q"})
    run.stub.add_response("get_query_results", {"status": "Complete", "results": [[
        {"field": "@timestamp", "value": stamp}, {"field": "@message", "value": ev["message"]}]]})
    result = CliRunner().invoke(cli.main, ["--since", "3d", "-o", "json"], catch_exceptions=False)
    assert result.exit_code == 0
    assert json.loads(result.stdout)["total"]["cost_usd"] == 2.0


def test_insights_fallback_note(run):
    run.stub.add_client_error("start_query", "AccessDeniedException")
    result = run(["--week"], [event(1, ms(2026, 12, 1, 10))])
    assert result.exit_code == 0
    assert "Logs Insights unavailable (AccessDeniedException)" in result.output


def test_csv_by_hour_keeps_the_repeated_hour_apart(run, paris):
    utc_midnight = int(datetime(2026, 10, 25, tzinfo=timezone.utc).timestamp() * 1000)
    events = [event(1, utc_midnight + 3_600_000 + 60_000), event(2, utc_midnight + 60_000)]
    result = run(["--since", "1d", "--by", "hour", "-o", "csv"], events)
    periods = [line.split(",")[0] for line in result.stdout.splitlines()[1:]]
    assert periods == ["2026-10-25 02:00 +02:00", "2026-10-25 02:00 +01:00"]


def test_tiny_costs_are_never_in_scientific_notation(run):
    # 3 input tokens and 1 output token of Nova Micro: $0.000005 (5e-06), $0.0000025 per call.
    events = [event(1, ms(2026, 12, 1, 10), inp=3, out=1), event(2, ms(2026, 12, 1, 11), inp=0, out=0)]
    csv_out = run(["--since", "1h", "-o", "csv"], events).stdout
    assert csv_out.splitlines()[1].endswith(",0.00000500,0.00000250,true")
    json_out = run(["--since", "1h", "-o", "json"], events).stdout
    assert "e-" not in json_out and "E-" not in json_out
    assert '"cost_usd": 0.000005,' in json_out and '"cost_per_call_usd": 0.0000025,' in json_out
    assert json.loads(json_out)["total"]["cost_usd"] == 5e-06


def test_cost_per_call_counts_priced_calls_only(run):
    # 1 Nova Micro call at $2.00 and 3 calls to an unpriced model.
    events = [event(1, ms(2026, 12, 1, 10), inp=2_000_000)] + [
        event(i, ms(2026, 12, 1, 10, i), model="acme.mystery-v1") for i in range(2, 5)]
    total = json.loads(run(["--since", "1h", "-o", "json"], events).stdout)["total"]
    assert (total["calls"], total["cost_usd"], total["cost_per_call_usd"]) == (4, 2.0, 2.0)
    assert total["price_known"] is False
    rows = {r["model_id"]: r for r in json.loads(run(["--since", "1h", "-o", "json"], events).stdout)["rows"]}
    assert rows["acme.mystery-v1"]["cost_per_call_usd"] is None
    assert rows[NOVA]["cost_per_call_usd"] == 2.0


def test_cost_per_call_is_null_when_nothing_is_priced(run):
    events = [event(1, ms(2026, 12, 1, 10), model="acme.mystery-v1")]
    total = json.loads(run(["--since", "1h", "-o", "json"], events).stdout)["total"]
    assert total["cost_per_call_usd"] is None
    assert run(["--since", "1h", "-o", "csv"], events).stdout.splitlines()[1].endswith(",,,false")


def test_threshold_help_says_priced_models_only():
    result = CliRunner().invoke(cli.main, ["--help"])
    assert "priced models only" in " ".join(result.output.split())
