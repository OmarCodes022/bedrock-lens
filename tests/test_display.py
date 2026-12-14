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


def test_burn_rate_projects_to_end_of_day(priced):
    from datetime import datetime
    start = int(datetime(2026, 12, 1).timestamp() * 1000)
    now = int(datetime(2026, 12, 1, 6).timestamp() * 1000)
    # $3.00 in 6 hours = $0.50/h, plus 18 more hours at that pace = $12.00.
    line = display.burn_rate_line({NOVA: _stats(3, 1_000_000, 1_000_000)}, start, now)
    assert "$0.5000/h" in line and "$12.00" in line and "priced models only" not in line


def test_burn_rate_flags_unpriced_models_and_skips_tiny_windows(priced):
    usage = {NOVA: _stats(1, 1_000_000, 0), "acme.mystery-v1": _stats(1, 1, 1)}
    assert "priced models only" in display.burn_rate_line(usage, 0, 3_600_000)
    assert display.burn_rate_line(usage, 0, 60_000) is None


def test_sparkline():
    assert display.sparkline([0, 0]) == "▁▁"
    assert display.sparkline([0, 1, 8]) == "▁▂█"
    assert display.sparkline([0.001, 100])[0] == "▂"  # any spend is visible


def test_hourly_spend_line(priced):
    from datetime import datetime
    start = int(datetime(2026, 12, 1, 9, 30).timestamp() * 1000)
    now = int(datetime(2026, 12, 1, 12, 10).timestamp() * 1000)
    hour = lambda h: int(datetime(2026, 12, 1, h).timestamp() * 1000) // 3_600_000  # noqa: E731
    hourly = {hour(9): {NOVA: _stats(1, 1_000_000, 0)},
              hour(12): {NOVA: _stats(1, 2_000_000, 0)}}
    line = display.hourly_spend_line(hourly, start, now)
    assert "09:00-12:00" in line and "▅▁▁█" in line and "$2.00" in line
    assert display.hourly_spend_line(hourly, now - 60_000, now) is None  # under 2 hours


def test_hourly_spend_line_keeps_the_last_24_hours(priced):
    now = 100 * 3_600_000
    line = display.hourly_spend_line({}, 0, now)
    spark = line.split("[magenta]")[1].split("[/magenta]")[0]
    assert len(spark) == display.SPARK_HOURS


def test_hourly_spend_line_keeps_the_repeated_hour_apart(priced, paris):
    # 2026-10-25: Paris clocks go back from 03:00 CEST to 02:00 CET at 01:00 UTC.
    first_0200 = 1_792_886_400_000 // 3_600_000   # 2026-10-25 00:00 UTC = 02:00 +02:00
    hourly = {first_0200: {NOVA: _stats(1, 1_000_000, 0)},
              first_0200 + 1: {NOVA: _stats(1, 2_000_000, 0)}}
    now = (first_0200 + 1) * 3_600_000 + 600_000      # 2026-10-25 01:10 UTC = 02:10 +01:00
    line = display.hourly_spend_line(hourly, first_0200 * 3_600_000, now)
    assert "02:00 +02:00-02:00 +01:00" in line
    assert "▅█" in line and "$2.00" in line  # two bars, not one merged hour
