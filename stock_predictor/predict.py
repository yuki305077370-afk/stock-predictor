"""1銘柄の翌営業日予測をまとめる。"""
from .backtest import run_backtest
from .models import make_model
from .news import sentiment


def predict_symbol(symbol, bars, model_name="logistic", headlines=None, backtest_days=250, name=None):
    """最新の終値時点での翌営業日予測と、直近 backtest_days 日のバックテスト成績を返す。"""
    model = make_model(model_name)
    start = max(120, len(bars) - 1 - backtest_days)
    result = run_backtest(bars, make_model(model_name), start=start)
    end = len(bars) - 1
    model.fit(bars, end)
    prob = model.predict(bars, end)
    out = {
        "symbol": symbol,
        "name": name or symbol,
        "model": model_name,
        "asOf": bars[end].date,
        "close": round(bars[end].close, 4),
        "probUp": round(prob, 4),
        "direction": "上昇" if prob > 0.5 else "下落" if prob < 0.5 else "中立",
        "backtest": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in result.summary().items()},
    }
    if headlines is not None:
        out["news"] = sentiment(headlines)
        out["news"]["score"] = round(out["news"]["score"], 3)
        out["news"]["headlines"] = [h["title"] if isinstance(h, dict) else h for h in headlines[:3]]
    return out
