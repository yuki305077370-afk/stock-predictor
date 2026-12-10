"""翌営業日に終値が上がるかを予測するモデル。

どのモデルも fit(bars, end) で end 日目の終値までのデータだけを使って学習し、
predict(bars, end) で end+1 日目に上がる確率 (0〜1) を返す。
"""
import math

from .features import FEATURE_NAMES, WARMUP, feature_row, sma


class SmaCrossModel:
    """短期移動平均が長期移動平均より上なら上昇と見る。"""

    name = "sma"

    def __init__(self, short=5, long=25):
        self.short, self.long = short, long

    def fit(self, bars, end):
        pass

    def predict(self, bars, end):
        closes = [b.close for b in bars[:end + 1]]
        s, l = sma(closes, self.short, end), sma(closes, self.long, end)
        if s is None or l is None:
            return 0.5
        return 0.6 if s > l else 0.4


class MomentumModel:
    """直近 window 日で上がっていれば続くと見る。"""

    name = "momentum"

    def __init__(self, window=10):
        self.window = window

    def fit(self, bars, end):
        pass

    def predict(self, bars, end):
        if end < self.window:
            return 0.5
        return 0.6 if bars[end].close > bars[end - self.window].close else 0.4


class LogisticModel:
    """特徴量 (features.FEATURE_NAMES) のロジスティック回帰。勾配降下で学習する。"""

    name = "logistic"

    def __init__(self, epochs=300, lr=0.1, l2=0.01, train_window=500):
        self.epochs, self.lr, self.l2, self.train_window = epochs, lr, l2, train_window
        self.weights = None
        self.mean = self.std = None

    def _dataset(self, bars, end):
        xs, ys = [], []
        # ラベルは翌日の終値が必要なので、学習に使えるのは end-1 日目まで
        for i in range(max(WARMUP, end - self.train_window), end):
            row = feature_row(bars, i)
            if row is not None:
                xs.append(row)
                ys.append(1.0 if bars[i + 1].close > bars[i].close else 0.0)
        return xs, ys

    def fit(self, bars, end):
        xs, ys = self._dataset(bars, end)
        if len(xs) < 30:
            self.weights = None
            return
        n, k = len(xs), len(FEATURE_NAMES)
        self.mean = [sum(x[j] for x in xs) / n for j in range(k)]
        self.std = [math.sqrt(sum((x[j] - self.mean[j]) ** 2 for x in xs) / n) or 1.0 for j in range(k)]
        zs = [self._scale(x) for x in xs]
        w = [0.0] * (k + 1)  # 最後が切片
        for _ in range(self.epochs):
            grad = [0.0] * (k + 1)
            for z, y in zip(zs, ys):
                err = _sigmoid(_dot(w, z)) - y
                for j in range(k):
                    grad[j] += err * z[j]
                grad[k] += err
            for j in range(k + 1):
                penalty = self.l2 * w[j] if j < k else 0.0
                w[j] -= self.lr * (grad[j] / n + penalty)
        self.weights = w

    def _scale(self, x):
        return [(v - m) / s for v, m, s in zip(x, self.mean, self.std)]

    def predict(self, bars, end):
        row = feature_row(bars, end)
        if self.weights is None or row is None:
            return 0.5
        return _sigmoid(_dot(self.weights, self._scale(row)))

    def coefficients(self):
        if self.weights is None:
            return {}
        return dict(zip(FEATURE_NAMES + ["bias"], self.weights))


def _dot(w, z):
    return sum(a * b for a, b in zip(w, z)) + w[-1]


def _sigmoid(x):
    if x < -30:
        return 0.0
    if x > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


MODELS = {cls.name: cls for cls in (SmaCrossModel, MomentumModel, LogisticModel)}


def make_model(name):
    try:
        return MODELS[name]()
    except KeyError:
        raise ValueError("unknown model %r (choose from %s)" % (name, ", ".join(MODELS)))
