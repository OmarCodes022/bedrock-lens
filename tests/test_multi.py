"""Multi-region (#17) and multi-account (#21) aggregation."""
from bedrock_lens.cloudwatch import aggregate, model_id_of
from bedrock_lens.display import build_table, total_cost
from bedrock_lens.export import to_csv
from conftest import NOVA


def _rec(region=None, account=None, inp=1_000_000):
    r = {"schemaType": "ModelInvocationLog", "modelId": NOVA, "input": {"inputTokenCount": inp},
         "output": {"outputTokenCount": 0}}
    if region:
        r["_region"] = region
    if account:
        r["_account"] = account
    return r


def test_untagged_records_keep_plain_model_keys():
    assert list(aggregate([_rec(), _rec()])) == [NOVA]


def test_region_and_account_split_rows_and_keep_model_id():
    usage = aggregate([_rec("us-east-1", "111"), _rec("eu-west-1", "111"), _rec("us-east-1", "111")])
    assert set(usage) == {("111", "us-east-1", NOVA), ("111", "eu-west-1", NOVA)}
    stats = usage[("111", "us-east-1", NOVA)]
    assert stats["calls"] == 2 and stats["region"] == "us-east-1" and stats["account"] == "111"
    assert model_id_of(("111", "us-east-1", NOVA), stats) == NOVA
    assert model_id_of(NOVA, {}) == NOVA


def test_each_region_is_priced_at_its_own_rates(priced, monkeypatch):
    from bedrock_lens import pricing
    monkeypatch.setitem(pricing._region_tables, "eu-west-1",
                        ([("novamicro", (3.0, 6.0, 0.0, 0.0, "Nova Micro"))], []))
    usage = aggregate([_rec("us-east-1"), _rec("eu-west-1")])
    # us-east-1 has no table of its own: it uses the default rates ($1), eu-west-1 costs $3.
    assert total_cost(usage) == 4.0


def test_table_and_csv_columns_only_when_used(priced):
    from io import StringIO

    from rich.console import Console

    def render(table):
        buf = StringIO()
        Console(file=buf, width=200).print(table)
        return buf.getvalue()

    plain = aggregate([_rec()])
    assert "Region" not in render(build_table(plain)) and "Account" not in render(build_table(plain))
    assert "region" not in to_csv(plain).splitlines()[0]

    multi = aggregate([_rec("us-east-1"), _rec("eu-west-1")])
    out = render(build_table(multi))
    assert "Region" in out and "Account" not in out and "eu-west-1" in out
    header, *rows = to_csv(multi).splitlines()
    assert header.endswith(",price_known,region")
    assert [r.split(",")[-1] for r in rows] == ["eu-west-1", "us-east-1"]

    both = aggregate([_rec("us-east-1", "111"), _rec("us-east-1", "222")])
    assert to_csv(both).splitlines()[0].endswith(",price_known,account,region")


# --- CLI: --region / --profile / --all-regions --------------------------------

import json
from datetime import datetime

import pytest
from botocore.stub import ANY
from click.testing import CliRunner

from bedrock_lens import cli, runner
from conftest import FakeSession

HOUR_AGO = int(datetime.now().timestamp() * 1000) - 600_000


def _event(i, inp=1_000_000, account=None):
    record = {"schemaType": "ModelInvocationLog", "modelId": NOVA,
              "input": {"inputTokenCount": inp}, "output": {"outputTokenCount": 0}}
    if account:
        record["accountId"] = account
    return {"eventId": f"e{i}", "timestamp": HOUR_AGO, "ingestionTime": HOUR_AGO,
            "message": json.dumps(record)}


@pytest.fixture
def multi(stubbed, priced, monkeypatch):
    """multi(events by (profile, region)) -> (invoke, calls): one stubbed logs client per source."""
    calls = {"sessions": [], "pricing": []}

    def setup(events: dict, errors: dict | None = None):
        clients = {}
        for key, evs in events.items():
            logs, stub = stubbed("logs", region=key[1])
            if errors and key in errors:
                stub.add_client_error("filter_log_events", errors[key])
            else:
                stub.add_response("filter_log_events", {"events": list(evs)}, {
                    "logGroupName": "g", "startTime": ANY, "endTime": ANY, "limit": 10_000})
            clients[key] = logs

        def make_session(region, profile, out=None, require_region=True):
            calls["sessions"].append((profile, region))
            return FakeSession(region=region, logs=clients.get((profile, region)),
                               bedrock=object(), iam=object())

        monkeypatch.setattr(cli, "make_session", make_session)
        monkeypatch.setattr(runner, "init_pricing",
                            lambda region, *a, **k: calls["pricing"].append((region, k.get("merge"))))
        monkeypatch.setattr(runner, "read_logging_config",
                            lambda bedrock: {"cloudWatchConfig": {"logGroupName": "g"}})
        monkeypatch.setattr(runner, "diagnose", lambda *a, **k: [])
        return lambda args: CliRunner(env={"COLUMNS": "200"}).invoke(
            cli.main, args, catch_exceptions=False)

    return setup, calls


def test_two_regions_are_merged_with_a_region_column(multi):
    setup, calls = multi
    invoke = setup({(None, "us-east-1"): [_event(1)], (None, "eu-west-1"): [_event(2), _event(3)]})
    result = invoke(["--since", "1h", "--region", "us-east-1", "--region", "eu-west-1"])
    assert result.exit_code == 0, result.output
    assert "Region" in result.output and "Account" not in result.output
    assert "us-east-1" in result.output and "eu-west-1" in result.output
    assert "$3.0000" in result.output  # 3 calls of $1 in total
    # Pricing loaded once per region; the second merges.
    assert calls["pricing"] == [("us-east-1", None), ("eu-west-1", True)]


def test_regions_can_be_comma_separated_and_deduplicated(multi):
    setup, calls = multi
    invoke = setup({(None, "us-east-1"): [_event(1)], (None, "eu-west-1"): [_event(2)]})
    result = invoke(["--since", "1h", "--region", "us-east-1,eu-west-1", "--region", "us-east-1",
                     "-o", "json"])
    rows = json.loads(result.stdout)["rows"]
    assert sorted(r["region"] for r in rows) == ["eu-west-1", "us-east-1"]
    assert all("account" not in r for r in rows)


def test_single_region_output_is_unchanged(multi):
    setup, _ = multi
    invoke = setup({(None, "us-east-1"): [_event(1)]})
    result = invoke(["--since", "1h", "--region", "us-east-1", "-o", "csv"])
    assert result.stdout.splitlines()[0].endswith(",price_known")


def test_profiles_add_an_account_column(multi):
    setup, calls = multi
    invoke = setup({("prod", "us-east-1"): [_event(1, account="111111111111")],
                    ("dev", "us-east-1"): [_event(2)]})
    result = invoke(["--since", "1h", "--region", "us-east-1", "--profile", "prod",
                     "--profile", "dev", "-o", "csv"])
    assert result.exit_code == 0, result.stderr
    header, *rows = result.stdout.splitlines()
    assert header.endswith(",price_known,account")
    # The account ID Bedrock logged, else the profile name.
    assert sorted(r.split(",")[-1] for r in rows) == ["111111111111", "dev"]


def test_profiles_times_regions(multi):
    setup, calls = multi
    events = {(p, r): [_event(i)] for i, (p, r) in enumerate(
        [("a", "us-east-1"), ("a", "eu-west-1"), ("b", "us-east-1"), ("b", "eu-west-1")])}
    invoke = setup(events)
    result = invoke(["--since", "1h", "--profile", "a,b", "--region", "us-east-1,eu-west-1",
                     "-o", "json"])
    data = json.loads(result.stdout)
    assert {(r["account"], r["region"]) for r in data["rows"]} == set(events)
    assert data["total"]["calls"] == 4
    assert sorted(calls["sessions"]) == sorted(events)


def test_one_failing_region_still_shows_the_others_and_exits_1(multi):
    setup, _ = multi
    invoke = setup({(None, "us-east-1"): [_event(1)], (None, "eu-west-1"): []},
                   errors={(None, "eu-west-1"): "AccessDeniedException"})
    result = invoke(["--since", "1h", "--region", "us-east-1,eu-west-1", "-o", "csv"])
    assert result.exit_code == 1
    assert len(result.stdout.splitlines()) == 2
    assert "eu-west-1" in result.stderr and "Access denied" in result.stderr


def test_all_regions_and_region_are_exclusive():
    result = CliRunner().invoke(cli.main, ["--all-regions", "--region", "us-east-1"])
    assert result.exit_code == 2 and "--all-regions" in result.output


def test_setup_refuses_several_regions():
    result = CliRunner().invoke(cli.main, ["--setup", "--region", "us-east-1,eu-west-1"])
    assert result.exit_code == 2 and "one region" in result.output


class _DiscoverySession:
    def __init__(self, clients):
        self._clients = clients
        self.region_name = None

    def get_available_regions(self, service):
        assert service == "bedrock"
        return list(self._clients)

    def client(self, service, region_name=None):
        return self._clients[region_name]


def test_logging_regions_keeps_only_regions_with_cloudwatch_logging(stubbed):
    from bedrock_lens.health import logging_regions
    clients = {}
    for region, reply in [("us-east-1", {"cloudWatchConfig": {"logGroupName": "g", "roleArn": "r"}}),
                          ("us-west-2", {}),
                          ("eu-west-1", {"s3Config": {"bucketName": "bucket"}}),
                          ("ap-south-2", "UnrecognizedClientException"),
                          ("eu-west-3", {"cloudWatchConfig": {"logGroupName": "h", "roleArn": "r"}})]:
        client, stub = stubbed("bedrock", region=region)
        if isinstance(reply, str):
            stub.add_client_error("get_model_invocation_logging_configuration", reply)
        else:
            stub.add_response("get_model_invocation_logging_configuration",
                              {"loggingConfig": reply} if reply else {})
        clients[region] = client
    assert logging_regions(_DiscoverySession(clients)) == ["us-east-1", "eu-west-3"]


def test_all_regions_reads_discovered_regions(multi, monkeypatch):
    setup, calls = multi
    invoke = setup({(None, "us-east-1"): [_event(1)], (None, "eu-west-3"): [_event(2)]})
    monkeypatch.setattr(cli, "logging_regions", lambda session: ["us-east-1", "eu-west-3"])
    result = invoke(["--since", "1h", "--all-regions", "-o", "json"])
    assert result.exit_code == 0
    assert sorted(r["region"] for r in json.loads(result.stdout)["rows"]) == ["eu-west-3", "us-east-1"]


def test_all_regions_with_nothing_found_exits_1(multi, monkeypatch):
    setup, _ = multi
    invoke = setup({})
    monkeypatch.setattr(cli, "logging_regions", lambda session: [])
    result = invoke(["--since", "1h", "--all-regions"])
    assert result.exit_code == 1
    assert "No region with Bedrock model invocation logging" in result.output


def _stop_after(monkeypatch, polls: int):
    """Make the live loop poll `polls` times, then stop as if Ctrl+C was pressed."""
    left = {"n": polls}

    def sleep(seconds):
        if left["n"] == 0:
            raise KeyboardInterrupt
        left["n"] -= 1

    monkeypatch.setattr(runner.time, "sleep", sleep)


def test_live_merges_regions(multi, monkeypatch):
    setup, calls = multi
    invoke = setup({(None, "us-east-1"): [_event(1)], (None, "eu-west-1"): [_event(2)]})
    _stop_after(monkeypatch, 0)
    result = invoke(["--live", "--since", "1h", "--region", "us-east-1,eu-west-1"])
    assert result.exit_code == 0, result.output
    assert "Region" in result.output and "eu-west-1" in result.output and "us-east-1" in result.output
    assert calls["pricing"] == [("us-east-1", None), ("eu-west-1", True)]
