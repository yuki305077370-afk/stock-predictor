import unittest

from stock_predictor import features
from stock_predictor.backtest import run_backtest
from stock_predictor.models import LogisticModel, MomentumModel, SmaCrossModel, make_model

from .helpers import autocorrelated, make_bars, random_walk


class FeatureTest(unittest.TestCase):
    def test_sma_and_pct_change(self):
        values = [1, 2, 3, 4, 5]
        self.assertEqual(features.sma(values, 3, 4), 4)
        self.assertIsNone(features.sma(values, 6, 4))
        self.assertAlmostEqual(features.pct_change(values, 4), 0.25)

    def test_rsi_bounds(self):
        up = list(range(1, 30))
        self.assertEqual(features.rsi(up, 28), 100.0)
        self.assertEqual(features.rsi(list(reversed(up)), 28), 0.0)
        self.assertEqual(features.rsi([5] * 20, 19), 50.0)

    def test_feature_row_needs_warmup(self):
        bars = random_walk(60)
        self.assertIsNone(features.feature_row(bars, 5))
        self.assertEqual(len(features.feature_row(bars, features.WARMUP)), len(features.FEATURE_NAMES))

    def test_feature_row_ignores_future(self):
        bars = random_walk(80, seed=1)
        changed = bars[:50] + random_walk(29, seed=99)[1:] + bars[79:]
        self.assertEqual(features.feature_row(bars, 49), features.feature_row(changed, 49))


class ModelTest(unittest.TestCase):
    def test_sma_cross_follows_trend(self):
        up = make_bars([0.01] * 40)
        down = make_bars([-0.01] * 40)
        self.assertGreater(SmaCrossModel().predict(up, 39), 0.5)
        self.assertLess(SmaCrossModel().predict(down, 39), 0.5)

    def test_momentum(self):
        self.assertGreater(MomentumModel().predict(make_bars([0.01] * 20), 20), 0.5)
        self.assertEqual(MomentumModel().predict(make_bars([0.01] * 5), 3), 0.5)

    def test_logistic_does_not_look_ahead(self):
        bars = random_walk(300, seed=2)
        a, b = LogisticModel(epochs=50), LogisticModel(epochs=50)
        a.fit(bars, 200)
        b.fit(bars[:201], 200)  # 201 日目以降を渡さなくても同じ結果になるはず
        self.assertEqual(a.weights, b.weights)
        self.assertEqual(a.predict(bars, 200), b.predict(bars[:201], 200))

    def test_logistic_untrained_is_neutral(self):
        model = LogisticModel()
        model.fit(random_walk(40), 39)
        self.assertEqual(model.predict(random_walk(40), 39), 0.5)

    def test_unknown_model(self):
        with self.assertRaises(ValueError):
            make_model("nope")


class BacktestTest(unittest.TestCase):
    def test_steady_uptrend(self):
        bars = make_bars([0.01] * 200)
        r = run_backtest(bars, SmaCrossModel(), start=50, cost_bps=0)
        self.assertEqual(r.accuracy, 1.0)
        self.assertEqual(r.baseline, 1.0)
        self.assertEqual(r.trades, 1)
        self.assertAlmostEqual(r.total_return, r.buy_hold_return, places=9)
        self.assertEqual(r.max_drawdown, 0.0)

    def test_cost_is_charged(self):
        bars = make_bars([0.01] * 200)
        free = run_backtest(bars, SmaCrossModel(), start=50, cost_bps=0)
        paid = run_backtest(bars, SmaCrossModel(), start=50, cost_bps=50)
        # 最初の日だけ、その日のリターンから 0.5% が引かれる
        self.assertAlmostEqual((1 + free.total_return) / 1.01 * (1.01 - 0.005), 1 + paid.total_return, places=9)

    def test_flat_in_downtrend(self):
        r = run_backtest(make_bars([-0.01] * 200), SmaCrossModel(), start=50)
        self.assertEqual(r.total_return, 0.0)
        self.assertEqual(r.exposure, 0.0)
        self.assertLess(r.buy_hold_return, -0.5)

    def test_short_profits_in_downtrend(self):
        r = run_backtest(make_bars([-0.01] * 200), SmaCrossModel(), start=50, allow_short=True, cost_bps=0)
        self.assertGreater(r.total_return, 0.5)

    def test_logistic_finds_planted_signal(self):
        bars = autocorrelated(600, seed=3)
        r = run_backtest(bars, LogisticModel(epochs=150), start=200)
        self.assertGreater(r.accuracy, 0.7)
        self.assertGreater(r.total_return, r.buy_hold_return)

    def test_random_walk_is_not_predictable(self):
        bars = random_walk(700, seed=4)
        r = run_backtest(bars, LogisticModel(epochs=100), start=200)
        self.assertLess(abs(r.accuracy - 0.5), 0.1)

    def test_too_short(self):
        with self.assertRaises(ValueError):
            run_backtest(random_walk(50), SmaCrossModel())

    def test_daily_log(self):
        bars = random_walk(200)
        r = run_backtest(bars, MomentumModel(), start=100)
        self.assertEqual(len(r.daily), r.days)
        self.assertEqual(r.daily[-1]["date"], bars[-1].date)
        self.assertAlmostEqual(r.daily[-1]["equity"] - 1, r.total_return)


if __name__ == "__main__":
    unittest.main()
