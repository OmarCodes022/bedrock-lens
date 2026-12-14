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


class _Raising:
    """A client whose every call raises exc (when exc is set)."""

    def __init__(self, exc):
        self.exc = exc

    def __getattr__(self, name):
        def call(*args, **kwargs):
            raise self.exc
        return call


@pytest.fixture
def multi(stubbed, priced, monkeypatch):
    """multi(events by (profile, region)) -> (invoke, calls): one stubbed logs client per source."""
    calls = {"sessions": [], "pricing": []}

    def setup(events: dict, errors: dict | None = None, build_errors: dict | None = None,
              accounts: dict | None = None, unused: set = frozenset()):
        """accounts: profile -> account ID that sts returns (or an error code); by default
        every profile is its own account. Each profile's sts is called at most once."""
        profiles = list(dict.fromkeys(p for p, _ in events))
        sts = {}
        if len(profiles) > 1:
            for i, p in enumerate(profiles):
                client, stub = stubbed("sts", region="us-east-1")
                account = (accounts or {}).get(p, f"{i + 1:012d}")
                if account.isdigit():
                    stub.add_response("get_caller_identity",
                                      {"Account": account, "UserId": "u", "Arn": "arn:aws:iam::1:user/u"})
                else:
                    stub.add_client_error("get_caller_identity", account)
                sts[p] = client
        clients = {}
        for key, evs in events.items():
            if build_errors and key in build_errors or key in unused:
                clients[key] = None  # never called
                continue
            if errors and isinstance(errors.get(key), Exception):
                clients[key] = _Raising(errors[key])
                continue
            logs, stub = stubbed("logs", region=key[1])
            if errors and key in errors:
                stub.add_client_error("filter_log_events", errors[key])
            else:
                stub.add_response("filter_log_events", {"events": list(evs)}, {
                    "logGroupName": "g", "startTime": ANY, "endTime": ANY, "limit": 10_000})
            clients[key] = logs

        def make_session(region, profile, out=None, require_region=True):
            calls["sessions"].append((profile, region))
            bedrock = _Raising((build_errors or {}).get((profile, region)))
            return FakeSession(region=region, logs=clients.get((profile, region)),
                               bedrock=bedrock, iam=object(), sts=sts.get(profile))

        monkeypatch.setattr(cli, "make_session", make_session)
        monkeypatch.setattr(runner, "init_pricing",
                            lambda region, *a, **k: calls["pricing"].append((region, k.get("merge"))))
        def read_logging_config(bedrock):
            if bedrock.exc is not None:
                raise bedrock.exc
            return {"cloudWatchConfig": {"logGroupName": "g"}}

        monkeypatch.setattr(runner, "read_logging_config", read_logging_config)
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
                    ("dev", "us-east-1"): [_event(2)]},
                   accounts={"prod": "111111111111", "dev": "222222222222"})
    result = invoke(["--since", "1h", "--region", "us-east-1", "--profile", "prod",
                     "--profile", "dev", "-o", "csv"])
    assert result.exit_code == 0, result.stderr
    header, *rows = result.stdout.splitlines()
    assert header.endswith(",price_known,account")
    # The account ID Bedrock logged, else the one sts returned.
    assert sorted(r.split(",")[-1] for r in rows) == ["111111111111", "222222222222"]


def test_profiles_times_regions(multi):
    setup, calls = multi
    events = {(p, r): [_event(i)] for i, (p, r) in enumerate(
        [("a", "us-east-1"), ("a", "eu-west-1"), ("b", "us-east-1"), ("b", "eu-west-1")])}
    invoke = setup(events)
    result = invoke(["--since", "1h", "--profile", "a,b", "--region", "us-east-1,eu-west-1",
                     "-o", "json"])
    data = json.loads(result.stdout)
    ids = {"a": "000000000001", "b": "000000000002"}
    assert {(r["account"], r["region"]) for r in data["rows"]} == {(ids[p], r) for p, r in events}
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
        self.configs = []

    def get_available_regions(self, service):
        assert service == "bedrock"
        return list(self._clients)

    def client(self, service, region_name=None, config=None):
        self.configs.append(config)
        return self._clients[region_name]


def _discovery(stubbed, replies: dict):
    """replies: region -> loggingConfig dict, an error code, or an exception to raise."""
    clients = {}
    for region, reply in replies.items():
        if isinstance(reply, Exception):
            clients[region] = _Raising(reply)
            continue
        client, stub = stubbed("bedrock", region=region)
        if isinstance(reply, str):
            stub.add_client_error("get_model_invocation_logging_configuration", reply)
        else:
            stub.add_response("get_model_invocation_logging_configuration",
                              {"loggingConfig": reply} if reply else {})
        clients[region] = client
    return _DiscoverySession(clients)


CW = {"cloudWatchConfig": {"logGroupName": "g", "roleArn": "r"}}


def test_logging_regions_keeps_only_regions_with_cloudwatch_logging(stubbed):
    from bedrock_lens.health import logging_regions
    session = _discovery(stubbed, {
        "us-east-1": CW, "us-west-2": {}, "eu-west-1": {"s3Config": {"bucketName": "bucket"}},
        "ap-south-2": "UnrecognizedClientException",  # opt-in region not enabled: quiet
        "eu-west-3": CW})
    assert logging_regions(session) == (["us-east-1", "eu-west-3"], {})
    # Short timeouts and a single retry, so an unreachable region can't stall the run.
    config = session.configs[0]
    assert config.connect_timeout == 2 and config.retries["total_max_attempts"] == 2


def test_logging_regions_raises_rejected_credentials_when_no_region_works(stubbed):
    from botocore.exceptions import ClientError

    from bedrock_lens.health import logging_regions
    session = _discovery(stubbed, {"us-east-1": "ExpiredTokenException",
                                   "eu-west-1": "ExpiredTokenException"})
    with pytest.raises(ClientError):
        logging_regions(session)


def test_logging_regions_raises_missing_credentials(stubbed):
    from botocore.exceptions import NoCredentialsError

    from bedrock_lens.health import logging_regions
    session = _discovery(stubbed, {"us-east-1": NoCredentialsError()})
    with pytest.raises(NoCredentialsError):
        logging_regions(session)


def test_logging_regions_reports_access_denied_and_read_timeouts(stubbed):
    from botocore.exceptions import ReadTimeoutError

    from bedrock_lens.health import logging_regions
    session = _discovery(stubbed, {"us-east-1": CW, "eu-west-1": "AccessDeniedException",
                                   "ap-southeast-2": ReadTimeoutError(endpoint_url="https://x")})
    found, errors = logging_regions(session)
    assert found == ["us-east-1"]
    assert "access denied" in errors["eu-west-1"]
    assert errors["ap-southeast-2"] == "ReadTimeoutError"


def test_logging_regions_skips_unreachable_regions_quietly(stubbed):
    from botocore.exceptions import ConnectTimeoutError, EndpointConnectionError

    from bedrock_lens.health import logging_regions
    session = _discovery(stubbed, {"us-east-1": CW,
                                   "me-south-1": ConnectTimeoutError(endpoint_url="https://x"),
                                   "ap-east-1": EndpointConnectionError(endpoint_url="https://x")})
    found, errors = logging_regions(session)
    assert found == ["us-east-1"]
    assert errors == {}


def test_all_regions_with_expired_credentials_is_friendly(stubbed, monkeypatch):
    session = _discovery(stubbed, {"us-east-1": "ExpiredToken", "eu-west-1": "ExpiredToken"})
    monkeypatch.setattr(cli, "make_session", lambda *a, **k: session)
    result = CliRunner().invoke(cli.main, ["--all-regions"])
    assert result.exit_code == 1 and "credentials were rejected" in result.output


def test_all_regions_with_a_denied_region_exits_1(multi, monkeypatch):
    setup, _ = multi
    invoke = setup({(None, "us-east-1"): [_event(1)]})
    monkeypatch.setattr(cli, "logging_regions",
                        lambda session: (["us-east-1"], {"eu-west-1": "access denied"}))
    result = invoke(["--since", "1h", "--all-regions", "-o", "csv"])
    assert result.exit_code == 1
    assert "Could not check eu-west-1: access denied" in result.stderr
    assert len(result.stdout.splitlines()) == 2


def test_all_regions_reads_discovered_regions(multi, monkeypatch):
    setup, calls = multi
    invoke = setup({(None, "us-east-1"): [_event(1)], (None, "eu-west-3"): [_event(2)]})
    monkeypatch.setattr(cli, "logging_regions", lambda session: (["us-east-1", "eu-west-3"], {}))
    result = invoke(["--since", "1h", "--all-regions", "-o", "json"])
    assert result.exit_code == 0
    assert sorted(r["region"] for r in json.loads(result.stdout)["rows"]) == ["eu-west-3", "us-east-1"]


def test_all_regions_with_nothing_found_exits_1(multi, monkeypatch):
    setup, _ = multi
    invoke = setup({})
    monkeypatch.setattr(cli, "logging_regions", lambda session: ([], {}))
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


def test_a_region_failing_to_set_up_does_not_abort_the_others(multi):
    from botocore.exceptions import ClientError, EndpointConnectionError
    setup, _ = multi
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "nope"}},
                         "GetModelInvocationLoggingConfiguration")
    invoke = setup({(None, "us-east-1"): [_event(1)], (None, "eu-west-1"): [],
                    (None, "ap-south-1"): []},
                   build_errors={(None, "eu-west-1"): EndpointConnectionError(endpoint_url="https://x"),
                                 (None, "ap-south-1"): denied})
    result = invoke(["--since", "1h", "--region", "us-east-1,eu-west-1,ap-south-1", "-o", "csv"])
    assert result.exit_code == 1
    assert len(result.stdout.splitlines()) == 2  # header + us-east-1
    assert "Could not read eu-west-1" in result.stderr and "EndpointConnectionError" in result.stderr
    assert "Could not read ap-south-1" in result.stderr and "AccessDeniedException" in result.stderr


def test_a_timeout_while_fetching_one_region_does_not_abort_the_others(multi):
    from botocore.exceptions import ReadTimeoutError
    setup, _ = multi
    invoke = setup({(None, "us-east-1"): [_event(1)], (None, "eu-west-1"): []},
                   errors={(None, "eu-west-1"): ReadTimeoutError(endpoint_url="https://x")})
    result = invoke(["--since", "1h", "--region", "us-east-1,eu-west-1", "-o", "json"])
    assert result.exit_code == 1
    assert json.loads(result.stdout)["total"]["calls"] == 1
    assert "Could not read eu-west-1" in result.stderr and "ReadTimeoutError" in result.stderr


def test_all_sources_failing_exits_1(multi):
    from botocore.exceptions import EndpointConnectionError
    setup, _ = multi
    err = EndpointConnectionError(endpoint_url="https://x")
    invoke = setup({(None, "us-east-1"): [], (None, "eu-west-1"): []},
                   build_errors={(None, "us-east-1"): err, (None, "eu-west-1"): err})
    result = invoke(["--since", "1h", "--region", "us-east-1,eu-west-1"])
    assert result.exit_code == 1 and result.output.count("Could not read") == 2


def test_single_source_network_error_stays_friendly(run, monkeypatch):
    from botocore.exceptions import EndpointConnectionError

    def boom(*a, **k):
        raise EndpointConnectionError(endpoint_url="https://logs.example")

    monkeypatch.setattr(runner, "fetch_log_records", boom)
    result = CliRunner().invoke(cli.main, ["--since", "1h"], catch_exceptions=False)
    assert result.exit_code == 1 and "Could not reach AWS" in result.output


def test_partial_data_with_a_breach_exits_1_and_warns(multi, monkeypatch):
    from bedrock_lens import alerts
    setup, _ = multi
    posted = []
    monkeypatch.setattr(alerts, "_post_webhook", lambda url, payload: posted.append(payload))
    invoke = setup({(None, "us-east-1"): [_event(1)], (None, "eu-west-1"): []},
                   errors={(None, "eu-west-1"): "AccessDeniedException"})
    result = invoke(["--since", "1h", "--region", "us-east-1,eu-west-1", "--threshold", "0.5",
                     "--notify", "https://h.example.com/x"])
    assert result.exit_code == 1
    assert "THRESHOLD EXCEEDED" in result.output
    assert "partial data" in result.stderr
    assert posted and "partial data" in posted[0]["text"]


def test_two_profiles_of_one_account_are_read_once(multi):
    setup, calls = multi
    same = [_event(1), _event(2)]
    invoke = setup({("a", "us-east-1"): same, ("b", "us-east-1"): same},
                   accounts={"a": "111111111111", "b": "111111111111"},
                   unused={("b", "us-east-1")})  # skipped before fetching: no logs call
    result = invoke(["--since", "1h", "--region", "us-east-1", "--profile", "a,b", "-o", "json"])
    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["total"]["calls"] == 2
    assert "Skipping profile b in us-east-1: account 111111111111 is already read through profile a" \
        in result.stderr


def test_unidentified_profile_is_kept_and_records_are_deduplicated(multi):
    setup, _ = multi
    same = [_event(1, account="111111111111"), _event(2, account="111111111111")]
    invoke = setup({("a", "us-east-1"): same, ("b", "us-east-1"): same},
                   accounts={"a": "111111111111", "b": "AccessDenied"})
    result = invoke(["--since", "1h", "--region", "us-east-1", "--profile", "a,b", "-o", "json"])
    assert result.exit_code == 0, result.stderr
    assert "Could not identify the account of profile b" in result.stderr
    # Both profiles were read, but the same (account, region, eventId) counts once.
    assert json.loads(result.stdout)["total"]["calls"] == 2


def test_live_deduplicates_the_same_events_from_two_sources(multi, monkeypatch):
    setup, _ = multi
    same = [_event(1, account="111111111111", inp=3_000_000)]
    invoke = setup({("a", "us-east-1"): same, ("b", "us-east-1"): same},
                   accounts={"a": "AccessDenied", "b": "AccessDenied"})
    _stop_after(monkeypatch, 0)
    result = invoke(["--live", "--since", "1h", "--region", "us-east-1", "--profile", "a,b"])
    assert result.exit_code == 0, result.output
    assert "$3.0000" in result.output and "$6.0000" not in result.output
