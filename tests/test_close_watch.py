import datetime as dt

from screener.core.close_watch import CloseWatch, moc_line, parse_moc, scheduled


def test_parses_a_moc_headline():
    v = parse_moc("MOC Imbalance S&P 500: +4702 mln Nasdaq 100: -1.2 bln Dow 30: +310 mln")
    assert v == {"spx": 4702.0, "ndx": -1200.0, "dow": 310.0}
    assert moc_line(v).startswith("MOC 3:50: S&P +$4.70B buy")


def test_ignores_other_headlines():
    assert parse_moc("S&P 500 futures rise 0.4% ahead of CPI") is None


def test_reads_an_index_change_table():
    cw = object.__new__(CloseWatch)
    text = ("<table><tr><td>Dec 22, 2026</td><td>S&P 500</td><td>Addition</td><td>Example Corp.</td>"
            "<td>EXMP</td><td>Information Technology</td></tr></table>")
    rows = cw.parse_spdji(text)
    assert rows and rows[0]["ticker"] == "EXMP" and rows[0]["action"] == "Addition"
    assert rows[0]["trade_day"] < rows[0]["effective"]          # funds trade at the close of the day before


def test_scheduled_rebalances_are_in_the_year():
    days = scheduled(2027)
    assert days and all(isinstance(d, dt.date) and d.year == 2027 for d, _ in days)
