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
    assert alerts.model_spend(usage, "*HAIKU*") == 10.0            # glob
    assert alerts.model_spend(usage, "claude 3 haiku") == 10.0     # display name
    assert alerts.model_spend(usage, "Claude-3-Haiku") == 10.0     # ID prefix, no provider
    assert alerts.model_spend(usage, "anthropic.claude-3-haiku-20240307-v1") == 10.0  # full ID
    assert alerts.model_spend(usage, "nova-micro") == 1.0          # prefix ending at -v1
    assert alerts.model_spend(usage, "haiku") == 0.0               # no bare substrings
    assert alerts.model_spend(usage, "nova") == 0.0
    found = alerts.breaches(usage, 5.0, [("*haiku*", 10.0), ("nova-micro", 2.0)])
    assert found == [
        {"type": "total", "model": None, "cost_usd": 11.0, "threshold_usd": 5.0},
        {"type": "model", "model": "*haiku*", "models": ["Claude 3 Haiku"], "cost_usd": 10.0,
         "threshold_usd": 10.0}]


SONNET_4 = "anthropic.claude-sonnet-4-20250514-v1"
SONNET_45 = "anthropic.claude-sonnet-4-5-20250929-v1"


@pytest.mark.parametrize("pattern, matches", [
    ("claude-sonnet-4", {SONNET_4}),
    ("anthropic.claude-sonnet-4", {SONNET_4}),
    ("claude-sonnet-4-5", {SONNET_45}),
    ("claude-sonnet-4*", {SONNET_4, SONNET_45}),
    ("claude sonnet 4", {SONNET_4}),
    ("claude-sonnet", set()),
])
def test_prefix_stops_at_a_version_boundary(priced, pattern, matches):
    from bedrock_lens import pricing
    pricing._model_names.update({SONNET_4: "Claude Sonnet 4", SONNET_45: "Claude Sonnet 4.5"})
    try:
        got = {m for m in (SONNET_4, SONNET_45) if alerts.model_matches(pattern, m, {})}
    finally:
        for m in (SONNET_4, SONNET_45):
            pricing._model_names.pop(m, None)
    assert got == matches


def test_model_spend_adds_up_regions(priced):
    from bedrock_lens.cloudwatch import aggregate
    records = [dict(json.loads(_event(i)["message"]), _region=r)
               for i, r in enumerate(["us-east-1", "eu-west-1"])]
    assert alerts.model_spend(aggregate(records), "nova-micro") == 2.0


def test_model_threshold_exits_3_and_names_the_model_on_stderr(run, two_priced):
    result = run(["--since", "1h", "--threshold-model", "*haiku*=5", "--threshold-model", "nova-micro=5"],
                 [_event(1, HAIKU), _event(2)])
    assert result.exit_code == 3
    assert "MODEL THRESHOLD EXCEEDED:  *haiku* (Claude 3 Haiku)  $10.0000 >= $5.00" in result.stderr
    assert "nova" not in result.stderr
    assert "MODEL THRESHOLD" not in result.stdout


def test_model_threshold_not_reached_exits_0(run, two_priced):
    result = run(["--since", "1h", "--threshold-model", "*haiku*=50"], [_event(1, HAIKU)])
    assert result.exit_code == 0 and "THRESHOLD" not in result.output


def test_global_and_model_thresholds_together(run, two_priced):
    result = run(["--since", "1h", "--threshold", "1", "--threshold-model", "nova-micro=0.5", "-o", "csv"],
                 [_event(1)])
    assert result.exit_code == 3
    assert "THRESHOLD EXCEEDED:  $1.0000 >= $1.00" in result.stderr
    assert "MODEL THRESHOLD EXCEEDED:  nova-micro (Nova Micro)" in result.stderr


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
        cli.main, ["--since", "1h", "--live", "--threshold-model", "nova-micro=1",
                   "--threshold-model", "*haiku*=5"], catch_exceptions=False)
    assert result.exit_code == 3
    assert result.stderr.count("MODEL THRESHOLD EXCEEDED:  nova-micro") == 1
    assert result.stderr.count("MODEL THRESHOLD EXCEEDED:  *haiku*") == 1


# --- Notifications -----------------------------------------------------------

ARN = "arn:aws:sns:eu-west-1:123456789012:alerts"


class _FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return b"ok"


@pytest.fixture
def posted(monkeypatch):
    """Requests sent with urllib.request.urlopen, as (request, timeout, decoded JSON body)."""
    sent = []

    def urlopen(request, timeout=None):
        sent.append((request, timeout, json.loads(request.data)))
        return _FakeResponse()

    monkeypatch.setattr(alerts.urllib.request, "urlopen", urlopen)
    return sent


@pytest.mark.parametrize("value", ["https://hooks.slack.com/services/T/B/x", "http://localhost:8080/h", f"sns:{ARN}"])
def test_valid_notify_targets(value):
    assert alerts.check_notify_target(value) == value


@pytest.mark.parametrize("value", ["hooks.slack.com/x", "ftp://x/y", "sns:", "sns:arn:aws:sqs:eu-west-1:1:q",
                                   "sns:arn:aws:sns::1:t", "https://", "https://h.example.com/a b",
                                   "https://h.example.com/x\n", "https://user:pw@h.example.com/x",
                                   "https://token@h.example.com/x", "https://:pw@h.example.com/x"])
def test_invalid_notify_targets(value):
    with pytest.raises(ValueError):
        alerts.check_notify_target(value)


def test_webhook_gets_the_payload_once(run, two_priced, posted):
    url = "https://hooks.example.com/secret-token"
    result = run(["--since", "1h", "--threshold", "5", "--threshold-model", "*haiku*=5",
                  "--notify", url], [_event(1, HAIKU), _event(2)])
    assert result.exit_code == 3
    assert len(posted) == 1
    request, timeout, body = posted[0]
    assert request.full_url == url and request.get_method() == "POST"
    assert request.get_header("Content-type") == "application/json"
    assert timeout == alerts.NOTIFY_TIMEOUT_SECONDS
    assert body["total_usd"] == 11.0 and body["threshold"] == 5.0
    assert body["label"] == "Last 1 hours"
    assert [(b["type"], b["model"]) for b in body["breaches"]] == [("total", None), ("model", "*haiku*")]
    assert body["breaches"][1]["models"] == ["Claude 3 Haiku"]
    assert "total $11.0000 >= $5.00" in body["text"]
    assert "*haiku* (Claude 3 Haiku) $10.0000 >= $5.00" in body["text"]


def test_no_notification_without_a_breach(run, two_priced, posted):
    result = run(["--since", "1h", "--threshold", "50", "--notify", "https://h.example.com/x"],
                 [_event(1)])
    assert result.exit_code == 0 and posted == []


def test_webhook_failure_is_a_warning_without_the_secret(run, two_priced, monkeypatch):
    def urlopen(request, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(alerts.urllib.request, "urlopen", urlopen)
    result = run(["--since", "1h", "--threshold", "0.5", "--notify",
                  "https://hooks.example.com/secret-token"], [_event(1)])
    assert result.exit_code == 3
    assert "Could not send the notification to https://hooks.example.com: OSError" in result.stderr
    assert "connection refused" not in result.stderr  # messages can echo secrets: type only
    assert "secret-token" not in result.output


def test_webhook_http_error_shows_only_the_status(run, two_priced, monkeypatch):
    import io
    import urllib.error

    url = "https://hooks.example.com:8443/secret-token"

    def urlopen(request, timeout=None):
        raise urllib.error.HTTPError(url, 403, "Forbidden secret-token", {}, io.BytesIO(b"secret-token"))

    monkeypatch.setattr(alerts.urllib.request, "urlopen", urlopen)
    result = run(["--since", "1h", "--threshold", "0.5", "--notify", url], [_event(1)])
    assert "Could not send the notification to https://hooks.example.com: HTTP 403" in result.stderr
    assert "secret-token" not in result.output and "8443" not in result.output


def test_sns_publish_uses_the_first_session(stubbed, priced, monkeypatch):
    from botocore.stub import ANY

    from conftest import FakeSession
    logs, logs_stub = stubbed("logs")
    sns, sns_stub = stubbed("sns", region="eu-west-1")
    logs_stub.add_response("filter_log_events", {"events": [_event(1)]})
    sns_stub.add_response("publish", {"MessageId": "m"}, {
        "TopicArn": ARN, "Subject": alerts.SNS_SUBJECT, "MessageStructure": "json", "Message": ANY})
    monkeypatch.setattr(cli, "make_session", lambda region, profile, out=None: FakeSession(
        logs=logs, sns=sns, bedrock=object(), iam=object()))
    monkeypatch.setattr(runner, "init_pricing", lambda *a, **k: None)
    monkeypatch.setattr(runner, "read_logging_config",
                        lambda bedrock: {"cloudWatchConfig": {"logGroupName": "g"}})
    monkeypatch.setattr(runner, "diagnose", lambda *a, **k: [])
    sent = []
    real_publish = sns.publish
    monkeypatch.setattr(sns, "publish", lambda **kw: (sent.append(kw), real_publish(**kw))[1])

    result = CliRunner().invoke(cli.main, ["--since", "1h", "--threshold", "1", "--notify", f"sns:{ARN}"],
                                catch_exceptions=False)
    assert result.exit_code == 3
    message = json.loads(sent[0]["Message"])
    assert json.loads(message["default"])["total_usd"] == 1.0
    assert message["email"].startswith("bedrock-lens: spend threshold exceeded")


def test_sns_failure_is_a_warning(priced):
    from io import StringIO

    from rich.console import Console

    class Broken:
        def client(self, *a, **k):
            raise RuntimeError("no sns here")

    buf = StringIO()
    alerts.send_notifications([f"sns:{ARN}"], {"text": "t"}, Broken(), Console(file=buf, width=200))
    assert "Could not send the notification to " + ARN + ": RuntimeError" in buf.getvalue()
    assert "no sns here" not in buf.getvalue()


def test_notify_needs_a_threshold():
    result = CliRunner().invoke(cli.main, ["--notify", "https://h.example.com/x", "--region", "eu-west-3"])
    assert result.exit_code == 2 and "--notify needs" in result.output


def test_bad_notify_target_is_a_usage_error():
    result = CliRunner().invoke(cli.main, ["--notify", "nope", "--threshold", "1"])
    assert result.exit_code == 2 and "webhook" in result.output


def test_live_notifies_once_per_breach(run, two_priced, posted, monkeypatch):
    import time
    now = int(time.time() * 1000)
    _live(monkeypatch, 3)
    run.stub.add_response("filter_log_events", {"events": []})
    run.stub.add_response("filter_log_events", {"events": [_event(1, ts=now)]})
    run.stub.add_response("filter_log_events", {"events": [_event(2, HAIKU, ts=now)]})
    run.stub.add_response("filter_log_events", {"events": [_event(3, HAIKU, ts=now)]})
    result = CliRunner(env={"COLUMNS": "200"}).invoke(
        cli.main, ["--since", "1h", "--live", "--threshold", "0.5", "--threshold-model", "*haiku*=5",
                   "--notify", "https://h.example.com/x"], catch_exceptions=False)
    assert result.exit_code == 3
    assert [[(b["type"], b["model"]) for b in body["breaches"]] for _, _, body in posted] == [
        [("total", None)], [("model", "*haiku*")]]
