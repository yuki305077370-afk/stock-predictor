import datetime
import random

from stock_predictor.data import Bar


def make_bars(returns, start_price=100.0, volume=1000.0):
    """日次リターンの列から日足を作る。"""
    bars, price = [], start_price
    bars.append(Bar("2024-01-01", price, price, price, price, volume))
    for i, r in enumerate(returns, start=1):
        new = price * (1 + r)
        day = (datetime.date(2024, 1, 1) + datetime.timedelta(days=i)).isoformat()
        bars.append(Bar(day, price, max(price, new), min(price, new), new, volume))
        price = new
    return bars


def random_walk(n, seed=0, drift=0.0, sd=0.01):
    rng = random.Random(seed)
    return make_bars([rng.gauss(drift, sd) for _ in range(n)])


def autocorrelated(n, seed=0, sd=0.01):
    """前日と同じ向きに動きやすい (8割) 系列。翌日方向に読める信号がある。"""
    rng = random.Random(seed)
    rets, sign = [], 1
    for _ in range(n):
        if rng.random() > 0.8:
            sign = -sign
        rets.append(sign * abs(rng.gauss(0, sd)) + 1e-4 * sign)
    return make_bars(rets)
