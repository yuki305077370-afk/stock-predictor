import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from stock_predictor import atlas, cli, data, news
from stock_predictor.predict import predict_symbol

from .helpers import random_walk


def chart_payload():
    day = 86400
    t0 = 1_700_000_000
    return {"chart": {"error": None, "result": [{
        "meta": {"gmtoffset": -18000, "symbol": "TEST"},
        "timestamp": [t0, t0 + day, t0 + 2 * day, t0 + 3 * day, t0 + 3 * day + 3600],
        "indicators": {
            "quote": [{"open": [10, 11, None, 13, 14], "high": [11, 12, 13, 14, 15],
                       "low": [9, 10, 11, 12, 13], "close": [10, 12, None, 13, 14],
                       "volume": [100, 200, 300, None, 500]}],
            "adjclose": [{"adjclose": [5, 6, None, 13, 14]}],
        }}]}}


RSS = b"""<?xml version="1.0"?><rss><channel>
<item><title>Micron surges on record revenue - Reuters</title><link>https://example.com/a</link>
<source>Reuters</source><pubDate>Tue, 08 Dec 2026 10:00:00 GMT</pubDate></item>
<item><title>\xe3\x82\xad\xe3\x82\xaa\xe3\x82\xaf\xe3\x82\xb7\xe3\x82\xa2\xe3\x81\x8c\xe6\x80\xa5\xe8\x90\xbd</title>
<link>https://example.com/b</link><pubDate>Wed, 09 Dec 2026 10:00:00 GMT</pubDate></item>
</channel></rss>"""

BRIEF = '''
WATCHLIST = [
    ("NVDA", "エヌビディア"),
    ("4661.T", "オリエンタルランド"),
]
NEWS_QUERY = {"4661.T": "Oriental Land"}
raise SystemExit("brief.py must not be executed")
'''


class DataTest(unittest.TestCase):
    def test_parse_chart(self):
        bars = data.parse_chart(chart_payload())
        # 欠損日を捨て、同じ日付の重複は新しい方を残す
        self.assertEqual([b.close for b in bars], [5, 6, 14])
        self.assertEqual(bars[0].open, 5)  # 調整後終値の比率で全体を補正
        self.assertEqual(len({b.date for b in bars}), 3)
        self.assertEqual(bars[-1].volume, 500)

    def test_drops_unfinished_session(self):
        payload = chart_payload()
        t_last = payload["chart"]["result"][0]["timestamp"][3]
        payload["chart"]["result"][0]["meta"]["currentTradingPeriod"] = {
            "regular": {"start": t_last - 60, "end": t_last + 23400}}
        during = data.parse_chart(payload, now=t_last + 7200)
        after = data.parse_chart(payload, now=t_last + 30000)
        self.assertEqual([b.close for b in during], [5, 6])  # 取引中の当日分は確定していないので使わない
        self.assertEqual([b.close for b in after], [5, 6, 14])

    def test_fills_latest_close_from_meta(self):
        payload = chart_payload()
        result = payload["chart"]["result"][0]
        t_next = result["timestamp"][3] + 86400
        # 引け直後は最新日の日足が空で、確定値は meta にだけある
        result["timestamp"].append(t_next)
        for key in ("open", "high", "low", "close", "volume"):
            result["indicators"]["quote"][0][key].append(None)
        result["indicators"]["adjclose"][0]["adjclose"].append(None)
        result["meta"].update({"regularMarketPrice": 16.0, "regularMarketTime": t_next + 23000,
                               "regularMarketDayHigh": 16.5, "regularMarketDayLow": 14.5,
                               "regularMarketVolume": 700,
                               "currentTradingPeriod": {"regular": {"start": t_next, "end": t_next + 23400}}})
        during = data.parse_chart(payload, now=t_next + 7200)
        after = data.parse_chart(payload, now=t_next + 30000)
        self.assertEqual([b.close for b in during], [5, 6, 14])  # 取引中は meta の値も使わない
        self.assertEqual([b.close for b in after], [5, 6, 14, 16.0])
        self.assertEqual((after[-1].high, after[-1].low, after[-1].volume), (16.5, 14.5, 700))
        # 日足にすでにある日は meta で上書きしない
        self.assertEqual([b.close for b in data.parse_chart(chart_payload())], [5, 6, 14])

    def test_chart_error(self):
        with self.assertRaises(ValueError):
            data.parse_chart({"chart": {"error": {"description": "No data found"}, "result": None}})

    def test_fetch_history_url(self):
        seen = []
        bars = data.fetch_history("^N225", "1y", fetcher=lambda url: seen.append(url) or chart_payload())
        self.assertIn("/chart/%5EN225?range=1y&interval=1d", seen[0])
        self.assertEqual(len(bars), 3)

    def test_csv_roundtrip_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            bars = random_walk(30)
            data.save_csv(bars, Path(tmp) / "x.csv")
            self.assertEqual(data.load_csv(Path(tmp) / "x.csv"), bars)
            calls = []
            fetcher = lambda url: calls.append(url) or chart_payload()
            first = data.load_or_fetch("TEST", tmp, "1y", fetcher)
            second = data.load_or_fetch("TEST", tmp, "1y", fetcher)
            self.assertEqual(len(calls), 1)
            self.assertEqual(first, second)


class NewsTest(unittest.TestCase):
    def test_parse_rss(self):
        items = news.parse_rss(RSS)
        self.assertEqual(items[0]["title"], "キオクシアが急落")  # 新しい順
        self.assertEqual(items[1]["title"], "Micron surges on record revenue")  # 配信元を外す
        self.assertEqual(items[1]["source"], "Reuters")

    def test_headline_score(self):
        self.assertEqual(news.headline_score("Micron surges on record revenue"), 1.0)
        self.assertEqual(news.headline_score("キオクシアが急落"), -1.0)
        self.assertEqual(news.headline_score("決算発表の日程"), 0.0)
        self.assertEqual(news.headline_score("Shares fall"), -1.0)
        self.assertEqual(news.headline_score("Waterfall project"), 0.0)  # 単語の一部では数えない

    def test_sentiment(self):
        s = news.sentiment([{"title": "株価が上昇"}, "株価が下落", "中立"])
        self.assertEqual((s["count"], s["positive"], s["negative"]), (3, 1, 1))
        self.assertEqual(s["score"], 0.0)


class AtlasTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "brief.py").write_text(BRIEF, encoding="utf-8")
        (self.dir / "data.json").write_text(json.dumps({"stocks": [
            {"symbol": "NVDA", "news": [{"title": "Nvidia shares rally", "url": "https://x"}]},
            {"symbol": "4661.T", "error": "timeout"},
        ]}), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_watchlist_without_running(self):
        watchlist, query = atlas.load_watchlist(self.dir)
        self.assertEqual(watchlist, [("NVDA", "エヌビディア"), ("4661.T", "オリエンタルランド")])
        self.assertEqual(query, {"4661.T": "Oriental Land"})

    def test_load_news(self):
        self.assertEqual(atlas.load_news(self.dir)["NVDA"][0]["title"], "Nvidia shares rally")
        self.assertEqual(atlas.load_news(self.dir)["4661.T"], [])

    def test_write_predictions(self):
        path = atlas.write_predictions(self.dir, [{"symbol": "NVDA"}])
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["predictions"], [{"symbol": "NVDA"}])
        self.assertEqual(path.name, "predictions.json")


class PredictAndCliTest(unittest.TestCase):
    def test_predict_symbol(self):
        bars = random_walk(400, seed=5)
        p = predict_symbol("TEST", bars, "logistic", headlines=["株価が上昇"])
        self.assertEqual(p["asOf"], bars[-1].date)
        self.assertTrue(0 <= p["probUp"] <= 1)
        self.assertIn(p["direction"], ("上昇", "下落", "中立"))
        self.assertEqual(p["backtest"]["days"], 250)
        self.assertEqual(p["news"]["positive"], 1)

    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(list(argv))
        return out.getvalue()

    def test_cli_backtest_and_predict_from_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = str(Path(tmp) / "t.csv")
            data.save_csv(random_walk(300, seed=6), csv_path)
            text = self.run_cli("backtest", "TEST", "--csv", csv_path)
            for name in ("sma", "momentum", "logistic"):
                self.assertIn(name, text)
            rows = json.loads(self.run_cli("backtest", "TEST", "--csv", csv_path, "--model", "sma", "--json"))
            self.assertEqual(rows[0]["model"], "sma")
            preds = json.loads(self.run_cli("predict", "TEST", "--csv", csv_path, "--json"))
            self.assertEqual(preds[0]["symbol"], "TEST")

    def test_cli_watchlist_writes_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "brief.py").write_text(BRIEF, encoding="utf-8")
            csv_path = str(d / "t.csv")
            data.save_csv(random_walk(300, seed=7), csv_path)
            text = self.run_cli("watchlist", "--atlas", tmp, "--csv", csv_path, "--write", "--cache", "", "--no-news", "--history", "")
            self.assertIn("オリエンタルランド", text)
            saved = json.loads((d / "predictions.json").read_text(encoding="utf-8"))
            self.assertEqual([p["symbol"] for p in saved["predictions"]], ["NVDA", "4661.T"])


if __name__ == "__main__":
    unittest.main()
