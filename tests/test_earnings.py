import json
import time
import tempfile
import unittest
from pathlib import Path

from stock_predictor import atlas, earnings

try:
    import numpy  # noqa: F401
except ImportError:
    numpy = None

from .helpers import random_walk


class EarningsTest(unittest.TestCase):
    def test_parse_submissions_keeps_only_results_8k(self):
        block = {"form": ["8-K", "8-K", "10-Q", "8-K"], "items": ["2.02,9.01", "5.02", "", "2.02"],
                 "filingDate": ["2026-11-17", "2026-10-01", "2026-11-20", "2014-02-01"]}
        self.assertEqual(earnings.parse_submissions([block]), ["2026-11-17"])

    def test_with_next_uses_known_date_or_estimate(self):
        past = ["2026-08-26", "2026-11-17"]
        self.assertEqual(earnings.with_next(past, "2027-02-25")[-1], "2027-02-25")
        self.assertEqual(earnings.with_next(past, None, today="2026-12-11")[-1], "2027-02-16")
        self.assertEqual(earnings.with_next([], "2027-02-25"), [])

    def test_fetch_earnings_skips_japanese_and_caches(self):
        calls = []

        def getter(url):
            calls.append(url)
            if url == earnings.TICKERS_URL:
                return {"0": {"ticker": "NVDA", "cik_str": 1045810}}
            return {"filings": {"recent": {"form": ["8-K"], "items": ["2.02"], "filingDate": ["2026-11-17"]}}}

        with tempfile.TemporaryDirectory() as d:
            got = earnings.fetch_earnings(["NVDA", "4661.T"], d, getter=getter)
            self.assertEqual(got, {"NVDA": ["2026-11-17"]})
            n = len(calls)
            self.assertEqual(earnings.fetch_earnings(["NVDA", "4661.T"], d, getter=getter), got)
            self.assertEqual(len(calls), n)  # 2回目はキャッシュ

    def test_load_next_earnings_from_atlas(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "data.json").write_text(json.dumps({"stocks": [
                {"symbol": "NVDA", "metrics": {"nextEarnings": int(time.mktime((2027, 2, 25, 12, 0, 0, 0, 0, -1)))}}, {"symbol": "MU", "metrics": {}}]}),
                encoding="utf-8")
            got = atlas.load_next_earnings(d)
            self.assertEqual(list(got), ["NVDA"])
            self.assertTrue(got["NVDA"] == "2027-02-25")

    @unittest.skipIf(numpy is None, "numpy が必要")
    def test_earnings_features(self):
        from stock_predictor import panel
        s = panel.Series("A", random_walk(60))  # 2024-01-01 から毎日
        f = panel.earnings_features(s, ["2024-01-10", "2024-02-01"], 5)
        self.assertEqual(f["earn_to"][0], 9)
        self.assertEqual(f["earn_in"][0], 0.0)
        self.assertEqual(f["earn_in"][5], 1.0)  # 1/6 から 1/10 まで4日
        self.assertEqual(f["earn_since"][10], 1)
        self.assertTrue(numpy.isnan(f["earn_to"][40]))  # 最後の決算より後は分からない

    def test_estimate_japan_projects_last_year(self):
        import datetime
        start = datetime.date(2024, 1, 1)
        dates = [(start + datetime.timedelta(days=i)).isoformat() for i in range(800)]
        volumes = [100.0] * 800
        spike = dates.index("2024-07-31")
        volumes[spike] = 500.0  # 2024-07-30 の決算の翌日に出来高が5倍
        est = earnings.estimate_japan(dates, volumes, today="2025-12-01", next_date="2026-01-28")
        self.assertIn("2025-07-29", est)  # 1年前の推定日 + 364日
        self.assertNotIn("2024-07-30", est)  # 推定したその年の日付は使わない
        self.assertEqual(est[-1], "2026-01-28")

    def test_earnings_move(self):
        dates = ["2024-01-%02d" % i for i in range(1, 31)] + ["2024-02-%02d" % i for i in range(1, 29)]
        closes = [100.0 * (1.01 if i % 2 else 0.99) ** 1 for i in range(len(dates))]  # ふだんは ±1%
        closes[40] = 110.0  # 決算の翌日に +10%
        earn_dates = [dates[39]]
        r = earnings.reactions(dates, closes, earn_dates)
        self.assertEqual(len(r), 1)
        self.assertAlmostEqual(r[0][1], 110.0 / closes[38] - 1)
        m = earnings.earnings_move(dates, closes, earn_dates, pool_ratio=1.6)
        # 過去が4回未満なら全銘柄の倍率×ふだんのブレだけ
        self.assertGreater(m["typical"], 0)
        self.assertAlmostEqual(m["range80"], round(m["typical"] * earnings.EARNINGS_RANGE80, 4), places=3)
        self.assertEqual(len(m["pastMoves"]), 1)


if __name__ == "__main__":
    unittest.main()
