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
