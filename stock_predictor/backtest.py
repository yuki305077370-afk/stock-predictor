"""ウォークフォワードのバックテスト。

各営業日 t の終値時点で、t 日目までのデータだけで学習・予測し、t+1 日目の値動きで答え合わせする。
売買ルール: 上がる確率が threshold を超えたら終値で買って翌日の終値まで持つ。それ以外は持たない
(allow_short なら空売り)。ポジションが変わるたびに cost_bps の手数料がかかる。
"""
import math
from dataclasses import dataclass, field


@dataclass
class BacktestResult:
    model: str
    days: int
    accuracy: float  # 方向の的中率
    base_rate: float  # 実際に上がった日の割合
    baseline: float  # いつも多い方 (上昇か下落) を答えた場合の的中率。これを超えて初めて意味がある
    total_return: float
    buy_hold_return: float
    max_drawdown: float
    sharpe: float  # 年率換算
    trades: int
    exposure: float  # ポジションを持っていた日の割合
    start_date: str = ""
    end_date: str = ""
    daily: list = field(default_factory=list, repr=False)

    def summary(self):
        return {k: v for k, v in self.__dict__.items() if k != "daily"}


def run_backtest(bars, model, start=120, refit_every=20, threshold=0.5, cost_bps=10.0, allow_short=False):
    if len(bars) < start + 2:
        raise ValueError("データが足りません (%d 日分、最低 %d 日必要)" % (len(bars), start + 2))
    cost = cost_bps / 10000.0
    equity, peak, max_dd = 1.0, 1.0, 0.0
    position, trades, hits, ups, held = 0, 0, 0, 0, 0
    rets, daily = [], []
    last_fit = None
    for t in range(start, len(bars) - 1):
        if last_fit is None or t - last_fit >= refit_every:
            model.fit(bars, t)
            last_fit = t
        prob = model.predict(bars, t)
        target = 1 if prob > threshold else (-1 if allow_short else 0)
        actual = bars[t + 1].close / bars[t].close - 1
        r = target * actual
        if target != position:
            r -= cost * abs(target - position)
            trades += 1
            position = target
        equity *= 1 + r
        peak = max(peak, equity)
        max_dd = max(max_dd, 1 - equity / peak)
        rets.append(r)
        up = actual > 0
        ups += up
        hits += (prob > 0.5) == up
        held += target != 0
        daily.append({"date": bars[t + 1].date, "prob_up": prob, "position": target,
                      "actual": actual, "equity": equity})
    n = len(rets)
    mean = sum(rets) / n
    sd = math.sqrt(sum((r - mean) ** 2 for r in rets) / n)
    return BacktestResult(
        model=getattr(model, "name", type(model).__name__),
        days=n,
        accuracy=hits / n,
        base_rate=ups / n,
        baseline=max(ups, n - ups) / n,
        total_return=equity - 1,
        buy_hold_return=bars[-1].close / bars[start].close - 1,
        max_drawdown=max_dd,
        sharpe=0.0 if sd == 0 else mean / sd * math.sqrt(252),
        trades=trades,
        exposure=held / n,
        start_date=bars[start + 1].date,
        end_date=bars[-1].date,
        daily=daily,
    )
