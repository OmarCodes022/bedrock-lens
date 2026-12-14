"""Tag breakdown by requestMetadata (#16)."""
import pytest

from bedrock_lens.cloudwatch import NO_TAG, aggregate_by_tag, aggregate_grouped, parse_by, tag_value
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
    assert tag_value(_rec(metadata), "app") == NO_TAG


def test_tag_value_reads_top_level_request_metadata():
    assert tag_value(_rec({"app": "chat", "team": "growth"}), "app") == "chat"
    assert tag_value(_rec({"build": 42}), "build") == "42"


def test_aggregate_by_tag_sorts_values_and_puts_none_last():
    records = [_rec({"app": "search"}), _rec(), _rec({"app": "chat"}), _rec({"app": "chat"}, inp=5)]
    groups = aggregate_by_tag(records, "app")
    assert list(groups) == ["chat", "search", NO_TAG]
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
