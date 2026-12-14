from rich.console import Console

from bedrock_lens import display

from conftest import NOVA


def _render(table) -> str:
    console = Console(width=200, record=True, color_system=None)
    console.print(table)
    return console.export_text()


def _stats(calls, inp, out):
    return {"calls": calls, "input_tokens": inp, "output_tokens": out,
            "cache_write_tokens": 0, "cache_read_tokens": 0, "is_global": False}


def test_cost_per_call_column(priced):
    # 4 calls, 1M input + 1M output tokens = $3.00, so $0.75 per call.
    text = _render(display.build_table({NOVA: _stats(4, 1_000_000, 1_000_000)}))
    assert "Cost/Call" in text
    assert "$3.0000" in text and "$0.750000" in text


def test_cost_per_call_is_na_for_unpriced_models(priced):
    text = _render(display.build_table({"acme.mystery-v1": _stats(2, 10, 10)}))
    row = next(line for line in text.splitlines() if "Mystery" in line)
    assert row.count("N/A") == 2


def test_period_table_has_subtotals_and_grand_total(priced):
    periods = {
        "2026-12-02": {NOVA: _stats(1, 1_000_000, 0)},
        "2026-12-01": {NOVA: _stats(3, 2_000_000, 0), "acme.mystery-v1": _stats(1, 5, 5)},
    }
    text = _render(display.build_period_table(periods))
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if "2026-12-01" in line)
    second = next(i for i, line in enumerate(lines) if "2026-12-02" in line)
    assert first < second  # periods in chronological order
    assert sum("subtotal" in line for line in lines) == 2
    total = next(line for line in lines if "TOTAL" in line)
    assert " 5 " in total and "N/A" in total  # 5 calls, one model unpriced


def test_total_cost(priced):
    assert display.total_cost({NOVA: _stats(1, 500_000, 250_000)}) == 1.0
