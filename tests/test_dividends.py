import datetime
import unittest
from unittest import mock

from stock_predictor import cli, dividends


def div_payload(events):
    """events: [(UTC のタイムスタンプ, 金額)]"""
    return {"chart": {"error": None, "result": [{
        "meta": {"gmtoffset": 32400},
        "events": {"dividends": {str(ts): {"amount": a, "date": ts} for ts, a in events}},
    }]}}


def ts(day):  # 東証の寄り付き 9:00 JST = 0:00 UTC
    return int(datetime.datetime.fromisoformat(day + "T00:00:00+00:00").timestamp())


class ExDateTest(unittest.TestCase):
    def test_month_end_record_dates(self):
        # 権利確定日が月末: 月の最後の営業日の1営業日前に落ちる
        self.assertEqual(dividends.ex_date_for(2026, 3), datetime.date(2026, 3, 30))  # 3/31 は火曜
        self.assertEqual(dividends.ex_date_for(2026, 9), datetime.date(2026, 9, 29))
        self.assertEqual(dividends.ex_date_for(2024, 3), datetime.date(2024, 3, 28))  # 3/31 は日曜
        self.assertEqual(dividends.ex_date_for(2025, 12), datetime.date(2025, 12, 29))  # 大晦日は休み

    def test_mid_month_record_date(self):
        self.assertEqual(dividends.ex_date_for(2027, 2, 20), datetime.date(2027, 2, 19))  # 2/20 は土曜

    def test_parse_uses_local_date(self):
        divs = dividends.parse_dividends(div_payload([(ts("2026-03-30"), 30.0), (ts("2025-09-29"), 25.0)]))
        self.assertEqual(divs, [("2025-09-29", 25.0), ("2026-03-30", 30.0)])


class NextExDividendTest(unittest.TestCase):
    divs = [("2025-09-26", 25.0), ("2026-03-30", 30.0), ("2026-09-29", 32.0)]

    def test_next_is_march(self):
        ex = dividends.next_ex_dividend(self.divs, 1600.0, today=datetime.date(2026, 12, 11))
        self.assertEqual(ex["exDate"], "2027-03-30")
        self.assertEqual(ex["amount"], 30.0)
        self.assertAlmostEqual(ex["dropPct"], 30.0 / 1600)

    def test_counts_business_days(self):
        ex = dividends.next_ex_dividend(self.divs, 1600.0, today=datetime.date(2027, 3, 26))  # 金曜
        self.assertEqual(ex["exDate"], "2027-03-30")
        self.assertEqual(ex["businessDaysUntil"], 2)

    def test_today_is_ex_date(self):
        ex = dividends.next_ex_dividend(self.divs, 1600.0, today=datetime.date(2026, 9, 29))
        self.assertEqual((ex["exDate"], ex["businessDaysUntil"]), ("2026-09-29", 0))

    def test_no_recent_dividends(self):
        self.assertIsNone(dividends.next_ex_dividend([("2020-03-27", 10.0)], 1000.0, today=datetime.date(2026, 12, 11)))
        self.assertIsNone(dividends.next_ex_dividend([], 1000.0))


class CliTest(unittest.TestCase):
    def test_adds_only_to_japanese_stocks(self):
        class Args:
            cache = None
        jp, us = {"symbol": "8306.T", "close": 2000.0}, {"symbol": "NVDA", "close": 180.0}
        found = {"exDate": "2027-03-30", "amount": 30.0, "dropPct": 0.0151234, "businessDaysUntil": 70}
        with mock.patch.object(dividends, "fetch_dividends", return_value=[("2026-09-29", 30.0)]) as f, \
                mock.patch.object(dividends, "next_ex_dividend", return_value=found):
            cli._add_ex_dividend(Args(), jp)
            cli._add_ex_dividend(Args(), us)
        f.assert_called_once()
        self.assertEqual(jp["exDividend"]["dropPct"], 0.0151)
        self.assertNotIn("exDividend", us)

    def test_network_failure_is_ignored(self):
        class Args:
            cache = None
        p = {"symbol": "8306.T", "close": 2000.0}
        with mock.patch.object(dividends, "fetch_dividends", side_effect=OSError("offline")):
            cli._add_ex_dividend(Args(), p)
        self.assertNotIn("exDividend", p)


if __name__ == "__main__":
    unittest.main()
