import unittest

try:
    import numpy as np
    import lightgbm  # noqa: F401
except ImportError:  # numpy と lightgbm が無い環境では飛ばす
    np = None

from .helpers import autocorrelated, make_bars, random_walk


@unittest.skipIf(np is None, "numpy と lightgbm が必要")
class PanelTest(unittest.TestCase):
    def setUp(self):
        from stock_predictor import panel
        self.P = panel

    def _ctx(self, n):
        bars = random_walk(n, seed=50)
        return {"^GSPC": self.P.Series("^GSPC", bars), "^N225": self.P.Series("^N225", bars)}

    def test_features_ignore_future(self):
        bars = random_walk(400, seed=1)
        changed = bars[:300] + random_walk(99, seed=9)[1:] + bars[399:]
        ctx = self._ctx(400)
        a = self.P.Panel([self.P.Series("A", bars)], ctx, horizon=5)
        b = self.P.Panel([self.P.Series("A", changed)], ctx, horizon=5)
        upto = int(np.where(a.dates == bars[299].date)[0][0]) + 1
        np.testing.assert_array_equal(np.nan_to_num(a.X[:upto], nan=-9), np.nan_to_num(b.X[:upto], nan=-9))

    def test_labels_and_label_end(self):
        bars = make_bars([0.01, -0.02, 0.03, 0.01, -0.01] * 60)
        s = self.P.Series("A", bars)
        y, end, fwd = self.P.labels(s, self._ctx(301), 2, "direction")
        self.assertEqual(y[0], 1.0 if bars[2].close > bars[0].close else 0.0)
        self.assertEqual(end[0], bars[2].date)
        self.assertTrue(np.isnan(y[-1]) and np.isnan(y[-2]))

    def test_walk_forward_uses_only_finished_labels(self):
        bars = autocorrelated(900, seed=3)
        pan = self.P.Panel([self.P.Series("A", bars)], self._ctx(900), horizon=1)
        probs = self.P.walk_forward(pan, bars[600].date, "lgbm", min_train=200)
        res = self.P.score(pan, probs)["A"]
        self.assertGreater(res["accuracy"], 0.7)  # 翌日方向に信号を仕込んだ系列は当てられる
        self.assertTrue(np.isnan(probs[pan.dates < bars[600].date]).all())

    def test_random_walk_near_half(self):
        series = [self.P.Series(s, random_walk(900, seed=i)) for i, s in enumerate("ABC")]
        pan = self.P.Panel(series, self._ctx(900), horizon=5)
        res = self.P.pooled(self.P.score(pan, self.P.walk_forward(pan, series[0].dates[600], "lgbm",
                                                                  min_train=500)))
        self.assertLess(abs(res["accuracy"] - 0.5), 0.08)

    def test_predict_move_scales_with_volatility(self):
        calm = self.P.Series("CALM", random_walk(700, seed=4, sd=0.005))
        wild = self.P.Series("WILD", random_walk(700, seed=5, sd=0.03))
        pan = self.P.Panel([calm, wild], self._ctx(700), horizon=20, target="volatility")
        moves = self.P.predict_move(pan, [calm, wild], [calm, wild], 20)
        self.assertLess(moves["CALM"], 0.06)
        self.assertGreater(moves["WILD"], 0.06)

    def test_overnight_uses_us_session_before_next_japan_day(self):
        jp = self.P.Series("8035.T", make_bars([0.01] * 5))  # 2024-01-01〜01-05
        us_bars = make_bars([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])  # 01-01〜01-07
        f = self.P.overnight_features(jp, {"^SOX": self.P.Series("^SOX", us_bars)})["on_sox"]
        # 01-02 の行 → 次の日本の営業日 01-03 より前の米国 (01-02 の取引、+1%)
        self.assertAlmostEqual(f[1], 0.01)
        # 最後の 01-05 (金) の行 → 次は 01-08 (月)、それより前の米国の最新 01-07 (+6%)
        self.assertAlmostEqual(f[-1], 0.06)

    def test_blend_sigma_and_range80(self):
        self.assertAlmostEqual(self.P.blend_sigma(0.01, 0.02, 0.04), 0.02)
        self.assertAlmostEqual(self.P.blend_sigma(0.01, 0.04, float("nan")), 0.02)  # 250日に足りない銘柄
        s = self.P.Series("NVDA", make_bars([0.01, -0.01] * 150))
        r = self.P.range80(s, 0.05, 5)
        self.assertGreater(r, 0)
        other = self.P.range80(self.P.Series("4661.T", make_bars([0.01, -0.01] * 150)), 0.05, 5)
        self.assertGreater(r, other)  # 半導体は掛け目が大きい


if __name__ == "__main__":
    unittest.main()
