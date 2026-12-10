"""終値の列から予測に使う指標を作る。どの値も「その日の終値までに分かること」だけを使う。"""
import math


def sma(values, window, end):
    """values[end - window + 1 .. end] の単純移動平均。足りなければ None。"""
    if end + 1 < window:
        return None
    return sum(values[end - window + 1:end + 1]) / window


def pct_change(values, end, lag=1):
    if end < lag or values[end - lag] == 0:
        return None
    return values[end] / values[end - lag] - 1


def rsi(values, end, window=14):
    if end < window:
        return None
    gains = losses = 0.0
    for i in range(end - window + 1, end + 1):
        diff = values[i] - values[i - 1]
        if diff > 0:
            gains += diff
        else:
            losses -= diff
    if gains + losses == 0:
        return 50.0
    return 100.0 * gains / (gains + losses)


def volatility(values, end, window=20):
    if end < window:
        return None
    rets = [values[i] / values[i - 1] - 1 for i in range(end - window + 1, end + 1)]
    mean = sum(rets) / window
    return math.sqrt(sum((r - mean) ** 2 for r in rets) / window)


FEATURE_NAMES = ["ret1", "ret5", "ret20", "sma5_gap", "sma20_gap", "sma_cross", "rsi14", "vol20", "volume_ratio"]
WARMUP = 25  # 全部の指標がそろうのに必要な日数


def feature_row(bars, end):
    """end 日目の終値時点での特徴量。そろわない日は None。"""
    closes = [b.close for b in bars[:end + 1]]
    volumes = [b.volume for b in bars[:end + 1]]
    s5, s20 = sma(closes, 5, end), sma(closes, 20, end)
    v20 = sma(volumes, 20, end)
    row = {
        "ret1": pct_change(closes, end, 1),
        "ret5": pct_change(closes, end, 5),
        "ret20": pct_change(closes, end, 20),
        "sma5_gap": None if s5 is None else closes[end] / s5 - 1,
        "sma20_gap": None if s20 is None else closes[end] / s20 - 1,
        "sma_cross": None if s5 is None or s20 is None else s5 / s20 - 1,
        "rsi14": None if rsi(closes, end) is None else (rsi(closes, end) - 50) / 50,
        "vol20": volatility(closes, end),
        "volume_ratio": None if not v20 else volumes[end] / v20 - 1,
    }
    if any(v is None for v in row.values()):
        return None
    return [row[name] for name in FEATURE_NAMES]
