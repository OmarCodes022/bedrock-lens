"""Per-model thresholds (#18) and notifications (#19)."""
import json
from datetime import datetime

import pytest
from click.testing import CliRunner

from bedrock_lens import alerts, cli, runner
from conftest import NOVA

TS = int(datetime(2026, 12, 1, 10).timestamp() * 1000)
HAIKU = "anthropic.claude-3-haiku-20240307-v1:0"


def _event(i, model=NOVA, inp=1_000_000, ts=TS):
    record = {"schemaType": "ModelInvocationLog", "modelId": model,
              "input": {"inputTokenCount": inp}, "output": {"outputTokenCount": 0}}
    return {"eventId": f"e{i}", "timestamp": ts, "ingestionTime": ts, "message": json.dumps(record)}


@pytest.fixture
def two_priced(priced, monkeypatch):
    """Nova Micro at $1 and Claude 3 Haiku at $10 per 1M input tokens."""
    from bedrock_lens import pricing
    monkeypatch.setattr(pricing, "_live_sorted", [
        ("claude3haiku", (10.0, 0.0, 0.0, 0.0, "Claude 3 Haiku")),
        ("novamicro", (1.0, 2.0, 0.0, 0.0, "Nova Micro"))])


@pytest.mark.parametrize("value, expected", [
    ("haiku=1.5", ("haiku", 1.5)), (" Nova Micro = 2 ", ("Nova Micro", 2.0)), ("a=b=3", ("a=b", 3.0))])
def test_parse_model_threshold(value, expected):
    assert alerts.parse_model_threshold(value) == expected


@pytest.mark.parametrize("value", ["haiku", "=1", "haiku=", "haiku=x", "haiku=-1"])
def test_parse_model_threshold_rejects(value):
    with pytest.raises(ValueError):
        alerts.parse_model_threshold(value)


def test_matching_is_case_insensitive_on_id_or_display_name(two_priced):
    from bedrock_lens.cloudwatch import aggregate
    usage = aggregate([json.loads(_event(1, HAIKU)["message"]), json.loads(_event(2)["message"])])
    assert alerts.model_spend(usage, "HAIKU") == 10.0
    assert alerts.model_spend(usage, "claude 3 haiku") == 10.0  # display name
    assert alerts.model_spend(usage, "nova-micro") == 1.0      # model ID
    assert alerts.model_spend(usage, "gpt") == 0.0
    found = alerts.breaches(usage, 5.0, [("haiku", 10.0), ("nova", 2.0)])
    assert found == [
        {"type": "total", "model": None, "cost_usd": 11.0, "threshold_usd": 5.0},
        {"type": "model", "model": "haiku", "cost_usd": 10.0, "threshold_usd": 10.0}]


def test_model_spend_adds_up_regions(priced):
    from bedrock_lens.cloudwatch import aggregate
    records = [dict(json.loads(_event(i)["message"]), _region=r)
               for i, r in enumerate(["us-east-1", "eu-west-1"])]
    assert alerts.model_spend(aggregate(records), "nova") == 2.0


def test_model_threshold_exits_3_and_names_the_model_on_stderr(run, two_priced):
    result = run(["--since", "1h", "--threshold-model", "haiku=5", "--threshold-model", "nova=5"],
                 [_event(1, HAIKU), _event(2)])
    assert result.exit_code == 3
    assert "MODEL THRESHOLD EXCEEDED:  haiku  $10.0000 >= $5.00" in result.stderr
    assert "nova" not in result.stderr
    assert "MODEL THRESHOLD" not in result.stdout


def test_model_threshold_not_reached_exits_0(run, two_priced):
    result = run(["--since", "1h", "--threshold-model", "haiku=50"], [_event(1, HAIKU)])
    assert result.exit_code == 0 and "THRESHOLD" not in result.output


def test_global_and_model_thresholds_together(run, two_priced):
    result = run(["--since", "1h", "--threshold", "1", "--threshold-model", "nova=0.5", "-o", "csv"],
                 [_event(1)])
    assert result.exit_code == 3
    assert "THRESHOLD EXCEEDED:  $1.0000 >= $1.00" in result.stderr
    assert "MODEL THRESHOLD EXCEEDED:  nova" in result.stderr


def test_bad_model_threshold_is_a_usage_error():
    result = CliRunner().invoke(cli.main, ["--threshold-model", "haiku", "--region", "eu-west-3"])
    assert result.exit_code == 2 and "MODEL=USD" in result.output


def _live(monkeypatch, polls):
    left = {"n": polls}

    def sleep(_):
        if left["n"] == 0:
            raise KeyboardInterrupt
        left["n"] -= 1

    monkeypatch.setattr(runner.time, "sleep", sleep)


def test_live_reports_each_breach_once(run, two_priced, monkeypatch):
    import time
    now = int(time.time() * 1000)
    _live(monkeypatch, 3)
    run.stub.add_response("filter_log_events", {"events": []})
    run.stub.add_response("filter_log_events", {"events": [_event(1, ts=now)]})            # nova $1
    run.stub.add_response("filter_log_events", {"events": [_event(2, HAIKU, ts=now)]})     # haiku $10
    run.stub.add_response("filter_log_events", {"events": [_event(3, HAIKU, ts=now)]})     # again
    result = CliRunner(env={"COLUMNS": "200"}).invoke(
        cli.main, ["--since", "1h", "--live", "--threshold-model", "nova=1",
                   "--threshold-model", "haiku=5"], catch_exceptions=False)
    assert result.exit_code == 3
    assert result.stderr.count("MODEL THRESHOLD EXCEEDED:  nova") == 1
    assert result.stderr.count("MODEL THRESHOLD EXCEEDED:  haiku") == 1
