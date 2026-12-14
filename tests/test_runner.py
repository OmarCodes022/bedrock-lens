import json
from datetime import datetime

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
    monkeypatch.setattr(cli, "make_session", lambda region, profile: FakeSession(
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
