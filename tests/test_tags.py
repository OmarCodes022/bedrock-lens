"""Tag breakdown by requestMetadata (#16)."""
import pytest

from bedrock_lens.cloudwatch import UNTAGGED, aggregate_by_tag, aggregate_grouped, parse_by, tag_value
from conftest import NOVA


def _rec(metadata=..., inp=10):
    r = {"schemaType": "ModelInvocationLog", "modelId": NOVA, "input": {"inputTokenCount": inp},
         "output": {"outputTokenCount": 0}}
    if metadata is not ...:
        r["requestMetadata"] = metadata
    return r


@pytest.mark.parametrize("metadata", [..., None, "app=x", ["app"], {}, {"app": ""}, {"app": None},
                                      {"other": "x"}])
def test_missing_or_odd_metadata_is_none(metadata):
    assert tag_value(_rec(metadata), "app") is UNTAGGED


def test_tag_value_reads_top_level_request_metadata():
    assert tag_value(_rec({"app": "chat", "team": "growth"}), "app") == "chat"
    assert tag_value(_rec({"build": 42}), "build") == "42"


def test_aggregate_by_tag_sorts_values_and_puts_none_last():
    records = [_rec({"app": "search"}), _rec(), _rec({"app": "chat"}), _rec({"app": "chat"}, inp=5)]
    groups = aggregate_by_tag(records, "app")
    assert list(groups) == ["chat", "search", UNTAGGED]
    assert groups["chat"][NOVA]["calls"] == 2 and groups["chat"][NOVA]["input_tokens"] == 15


@pytest.mark.parametrize("value, expected", [
    (None, (None, None)), ("day", ("day", None)), ("hour", ("hour", None)),
    ("tag:app", ("tag", "app")), ("tag: team ", ("tag", "team"))])
def test_parse_by(value, expected):
    assert parse_by(value) == expected


@pytest.mark.parametrize("value", ["week", "tag:", "tag", "app"])
def test_parse_by_rejects_bad_values(value):
    with pytest.raises(ValueError):
        parse_by(value)


def test_aggregate_grouped_dispatches():
    assert list(aggregate_grouped([_rec({"app": "a"})], "tag:app")) == ["a"]


# --- CLI ---------------------------------------------------------------------

import json
from datetime import datetime

from click.testing import CliRunner

from bedrock_lens import cli


def _event(i, metadata=..., inp=1_000_000):
    ts = int(datetime(2026, 12, 1, 10).timestamp() * 1000)
    return {"eventId": f"e{i}", "timestamp": ts, "ingestionTime": ts,
            "message": json.dumps(_rec(metadata, inp))}


EVENTS = [_event(1, {"app": "search"}), _event(2), _event(3, {"app": "chat"}),
          _event(4, {"app": "chat", "team": "x"})]


def test_by_tag_table(run):
    result = run(["--since", "1h", "--by", "tag:app"], EVENTS)
    assert result.exit_code == 0
    out = result.output
    assert "Tag: app" in out and out.count("subtotal") == 3
    assert out.index("chat") < out.index("search") < out.index("(untagged)")
    assert "$4.0000" in out


def test_by_tag_csv_has_a_tag_column(run):
    result = run(["--since", "1h", "--by", "tag:app", "-o", "csv"], EVENTS)
    header, *rows = result.stdout.splitlines()
    assert header.startswith("tag,model_id,")
    assert [r.split(",")[0] for r in rows] == ["chat", "search", ""]
    assert rows[0].split(",")[3] == "2"  # two calls tagged chat


def test_by_tag_json(run):
    data = json.loads(run(["--since", "1h", "--by", "tag:team", "-o", "json"], EVENTS).stdout)
    assert data["by"] == "tag:team"
    assert [(r["tag"], r["calls"]) for r in data["rows"]] == [("x", 1), (None, 3)]
    assert data["total"]["calls"] == 4


def test_bad_by_value_is_a_usage_error():
    result = CliRunner().invoke(cli.main, ["--by", "tag:", "--region", "eu-west-3"])
    assert result.exit_code == 2 and "tag:KEY" in result.output


def test_a_real_none_tag_stays_apart_from_untagged(run):
    events = [_event(1, {"app": "(none)"}), _event(2, {"app": "(untagged)"}), _event(3)]
    groups = aggregate_by_tag([json.loads(e["message"]) for e in events], "app")
    assert list(groups) == ["(none)", "(untagged)", UNTAGGED]
    assert all(g[NOVA]["calls"] == 1 for g in groups.values())
    data = json.loads(run(["--since", "1h", "--by", "tag:app", "-o", "json"], events).stdout)
    assert [r["tag"] for r in data["rows"]] == ["(none)", "(untagged)", None]
    table = run(["--since", "1h", "--by", "tag:app"], events).output
    assert table.count("subtotal") == 3
