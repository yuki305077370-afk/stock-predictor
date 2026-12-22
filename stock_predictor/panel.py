"""複数銘柄をまとめて学習し、何日か先の上げ下げを予測する (LightGBM)。

- 当てる対象: horizon 営業日先の終値が今日より高いか (target="direction")、
  同じ期間に地元の指数 (米国株は S&P500、日本株は日経平均) より上がるか (target="relative")、
  先 horizon 日の値動きの大きさが直近 horizon 日より大きくなるか (target="volatility")。
- 材料: 値動き・出来高の指標に加えて、S&P500・日経平均・SOX 指数・VIX・ドル円の動き、
  出来高が急に増えた日 (決算発表の日に多い) からの日数、曜日と月。
- 検証: 月ごとのウォークフォワード。各月の初めの時点で答えが出ているデータ
  (horizon 日先の終値がその月より前に確定している行) だけで学習し、その月の毎日を予測する。

numpy と lightgbm が必要 (pip install lightgbm)。標準ライブラリだけの他のコマンドには影響しない。
"""
import datetime
import math

from . import data

# 市場全体の動きを見るための系列。値は「どの市場の終値か」
CONTEXT = {"^GSPC": "us", "^N225": "jp", "^SOX": "us", "^VIX": "us", "JPY=X": "fx"}
HOME_INDEX = {"us": "^GSPC", "jp": "^N225"}

# 監視銘柄に加えて一緒に学習させる銘柄 (半導体・大型株を中心に日米から)
EXTRA_UNIVERSE = [
    "AVGO", "TSM", "INTC", "QCOM", "AMAT", "LRCX", "KLAC", "TXN", "ADI", "ASML",
    "MSFT", "AAPL", "GOOGL", "AMZN", "META",
    "8035.T", "6857.T", "6146.T", "6920.T", "6723.T", "7203.T", "6758.T", "9984.T",
    "9983.T", "8306.T", "4502.T", "9432.T", "2802.T", "9020.T",
]

LGBM_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_data_in_leaf=200,
                   bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, lambda_l2=5.0, verbose=-1)


def market_of(symbol):
    return "jp" if symbol.endswith(".T") else "us"


def _np():
    import numpy as np
    return np


class Series:
    """1銘柄の日足を numpy 配列にしたもの。"""

    def __init__(self, symbol, bars):
        np = _np()
        self.symbol = symbol
        self.dates = np.array([b.date for b in bars])
        self.open = np.array([b.open for b in bars], dtype=float)
        self.high = np.array([b.high for b in bars], dtype=float)
        self.low = np.array([b.low for b in bars], dtype=float)
        self.close = np.array([b.close for b in bars], dtype=float)
        self.volume = np.array([b.volume for b in bars], dtype=float)


# ---- 計算の部品 (どれも「その日の終値まで」の値だけを使う) ----

def _shift(x, k):
    np = _np()
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[:len(x) - k]
    return out


def _ret(x, k):
    return x / _shift(x, k) - 1


def _rolling(x, w, fn):
    np = _np()
    out = np.full(len(x), np.nan)
    if len(x) >= w:
        win = np.lib.stride_tricks.sliding_window_view(x, w)
        with np.errstate(all="ignore"):
            out[w - 1:] = fn(win, axis=1)
    return out


def _mean(x, w):
    return _rolling(x, w, _np().mean)


def _std(x, w):
    return _rolling(x, w, _np().std)


def _rsi(close, w=14):
    np = _np()
    diff = np.diff(close, prepend=np.nan)
    gain = _rolling(np.where(diff > 0, diff, 0.0), w, np.sum)
    loss = _rolling(np.where(diff < 0, -diff, 0.0), w, np.sum)
    with np.errstate(all="ignore"):
        r = np.where(gain + loss > 0, gain / (gain + loss), 0.5)
    r[:w] = np.nan
    return (r - 0.5) * 2


def _days_since(flag, cap=120):
    """flag が立った日からの営業日数 (上限 cap)。"""
    out, last = [], None
    for i, f in enumerate(flag):
        if f:
            last = i
        out.append(cap if last is None else min(cap, i - last))
    return _np().array(out, dtype=float)


def _asof(ctx_dates, dates, strict):
    """dates の各日に使ってよい ctx の行番号 (なければ -1)。
    strict=True はその日より前の日付だけ (違う市場の同じ日付は、まだ引けていないことがあるため)。"""
    return _np().searchsorted(ctx_dates, dates, side="left" if strict else "right") - 1


def _take(values, idx):
    np = _np()
    out = np.full(len(idx), np.nan)
    ok = idx >= 0
    out[ok] = values[idx[ok]]
    return out


def stock_features(s):
    np = _np()
    c, v = s.close, s.volume
    r1 = _ret(c, 1)
    vol20 = _std(np.nan_to_num(r1), 20)
    vol60 = _std(np.nan_to_num(r1), 60)
    logv = np.log1p(v)
    med60 = _rolling(v, 60, np.median)
    spike = (v > 3 * med60) & (med60 > 0)
    with np.errstate(all="ignore"):
        f = {
            "ret1": r1, "ret5": _ret(c, 5), "ret20": _ret(c, 20), "ret60": _ret(c, 60),
            "ret120": _ret(c, 120),
            "gap5": c / _mean(c, 5) - 1, "gap20": c / _mean(c, 20) - 1, "gap50": c / _mean(c, 50) - 1,
            "gap200": c / _mean(c, 200) - 1,
            "rsi14": _rsi(c),
            "vol20": vol20, "vol_ratio": vol20 / vol60,
            "volu1": logv - _mean(logv, 20), "volu5": _mean(logv, 5) - _mean(logv, 20),
            "range5": _mean((s.high - s.low) / c, 5),
            "open_gap": s.open / _shift(c, 1) - 1,
            "hi252": c / _rolling(c, 252, np.max) - 1, "lo252": c / _rolling(c, 252, np.min) - 1,
            "since_spike": _days_since(spike),
        }
        # 文献 (HAR 型の実現ボラ) で値動きの大きさの予測に効くとされる指標。1週間先の幅の誤差が 59% から 48% に減った
        hl = np.log(s.high / s.low) ** 2 / (4 * np.log(2))  # 高値と安値の差から測るブレ (Parkinson)
        co = np.log(c / s.open)
        gk = 0.5 * np.log(s.high / s.low) ** 2 - (2 * np.log(2) - 1) * co ** 2  # Garman-Klass
        r0 = np.nan_to_num(r1)
        f.update({"rv1": np.abs(r1), "rv5": np.sqrt(_mean(r0 ** 2, 5)), "rv22": np.sqrt(_mean(r0 ** 2, 22)),
                  "pk5": np.sqrt(_mean(hl, 5)), "pk22": np.sqrt(_mean(hl, 22)),
                  "gk22": np.sqrt(np.maximum(_mean(gk, 22), 0)),
                  "down22": np.sqrt(_mean(np.where(r0 < 0, r0, 0.0) ** 2, 22))})
    f["since_spike"][:60] = np.nan
    days = [datetime.date.fromisoformat(d) for d in s.dates]
    f["weekday"] = np.array([d.weekday() for d in days], dtype=float)
    f["month"] = np.array([d.month for d in days], dtype=float)
    f["is_jp"] = np.full(len(c), 1.0 if market_of(s.symbol) == "jp" else 0.0)
    return f


def earnings_features(s, dates, horizon):
    """次の決算までの日数・前の決算からの日数・先 horizon 営業日に決算が入るか。決算日が無い銘柄は空。

    決算日は数週間前に発表されるので、次の決算日は「その時点で分かっていること」として扱う。
    """
    np = _np()
    n = len(s.close)
    f = {k: np.full(n, np.nan) for k in ("earn_to", "earn_since", "earn_in")}
    if not dates:
        return f
    d = np.array([datetime.date.fromisoformat(x).toordinal() for x in s.dates])
    eo = np.array([datetime.date.fromisoformat(x).toordinal() for x in dates])
    i = np.searchsorted(eo, d, side="left")  # 今日の引け後の発表も「次」に含める
    nxt = np.where(i < len(eo), eo[np.minimum(i, len(eo) - 1)] - d, np.nan)
    prev = np.where(i > 0, d - eo[np.maximum(i - 1, 0)], np.nan)
    nxt[d > eo[-1]] = np.nan
    f["earn_to"] = np.minimum(nxt, 120)
    f["earn_since"] = np.minimum(prev, 120)
    f["earn_in"] = np.where(np.isnan(nxt), np.nan, (nxt < horizon * 1.45).astype(float))
    return f


def context_features(s, ctx):
    """市場全体の材料を s の日付に合わせて並べる。"""
    np = _np()
    home = market_of(s.symbol)
    f = {}
    for sym, mkt in CONTEXT.items():
        if sym not in ctx:
            continue
        cs = ctx[sym]
        idx = _asof(cs.dates, s.dates, strict=(mkt != home))
        name = sym.strip("^").replace("=X", "").lower()
        if sym == "^VIX":
            f["vix"] = _take(cs.close, idx)
            f["vix_ret5"] = _take(_ret(cs.close, 5), idx)
            continue
        f[name + "_ret1"] = _take(_ret(cs.close, 1), idx)
        f[name + "_ret5"] = _take(_ret(cs.close, 5), idx)
        f[name + "_ret20"] = _take(_ret(cs.close, 20), idx)
        with np.errstate(all="ignore"):
            f[name + "_gap50"] = _take(cs.close / _mean(cs.close, 50) - 1, idx)
    hi = HOME_INDEX[home]
    if hi in ctx:
        idx = _asof(ctx[hi].dates, s.dates, strict=False)
        for k in (5, 20, 60):
            f["rel%d" % k] = _ret(s.close, k) - _take(_ret(ctx[hi].close, k), idx)
    return f


def labels(s, ctx, horizon, target):
    """horizon 営業日先の答え (1/0、まだ分からなければ NaN)、その答えが確定する日付、先の騰落率。"""
    np = _np()
    n = len(s.close)
    fwd = np.full(n, np.nan)
    end = np.array([""] * n, dtype=object)
    if n > horizon:
        fwd[:n - horizon] = s.close[horizon:] / s.close[:n - horizon] - 1
        end[:n - horizon] = s.dates[horizon:]
    excess = fwd
    if target == "volatility":  # 先 horizon 日の値動きの大きさが、直近 horizon 日より大きくなるか
        r = _ret(s.close, 1)
        past = _std(np.nan_to_num(r), horizon)
        future = np.full(n, np.nan)
        if n > horizon:
            future[:n - horizon] = past[horizon:]
        excess = future - past
    elif target == "relative":
        hi = ctx[HOME_INDEX[market_of(s.symbol)]]
        i0 = _asof(hi.dates, s.dates, strict=False)
        i1 = np.full(n, -1)
        i1[:n - horizon] = i0[horizon:]
        excess = fwd - (_take(hi.close, i1) / _take(hi.close, i0) - 1)
    y = np.where(np.isnan(excess), np.nan, (excess > 0).astype(float))
    return y, end, fwd


class Panel:
    """全銘柄の特徴量と答えを縦に積んだ表。"""

    def __init__(self, series, ctx, horizon=20, target="direction", warmup=120, earnings=None,
                 extra_features=None):
        np = _np()
        self.horizon, self.target = horizon, target
        cols, rows = None, []
        for s in series:
            f = stock_features(s)
            f.update(context_features(s, ctx))
            if earnings is not None:  # {銘柄: [決算日, ...]}。値動きの大きさの予測で使う
                f.update(earnings_features(s, earnings.get(s.symbol), horizon))
            if extra_features is not None:  # s を受け取って {名前: 配列} を返す関数
                f.update(extra_features(s))
            y, end, fwd = labels(s, ctx, horizon, target)
            if cols is None:
                cols = sorted(f)
            keep = np.arange(len(s.close)) >= warmup
            rows.append((np.column_stack([f.get(c, np.full(len(s.close), np.nan)) for c in cols])[keep],
                         y[keep], end[keep], fwd[keep], s.dates[keep], np.full(keep.sum(), s.symbol)))
        self.columns = cols
        self.X = np.vstack([r[0] for r in rows])
        self.y = np.concatenate([r[1] for r in rows])
        self.label_end = np.concatenate([r[2] for r in rows])
        self.fwd = np.concatenate([r[3] for r in rows])
        self.dates = np.concatenate([r[4] for r in rows])
        self.symbols = np.concatenate([r[5] for r in rows])


def fit_lgbm(X, y, seed=0):
    import lightgbm  # scikit-learn なしで使えるよう、素の学習 API を使う
    params = dict(LGBM_PARAMS, objective="binary", seed=seed, num_threads=0)
    rounds = params.pop("n_estimators")
    return lightgbm.train(params, lightgbm.Dataset(X, label=y), num_boost_round=rounds)


def _fit_predict(model_name, X_train, y_train, X_test):
    np = _np()
    if model_name == "lgbm":
        return fit_lgbm(X_train, y_train).predict(X_test)
    if model_name == "logit":
        mu, sd = np.nanmean(X_train, axis=0), np.nanstd(X_train, axis=0)
        sd[~(sd > 0)] = 1.0
        z = np.nan_to_num((X_train - mu) / sd)
        zt = np.nan_to_num((X_test - mu) / sd)
        z, zt = np.clip(z, -5, 5), np.clip(zt, -5, 5)
        w, b = np.zeros(z.shape[1]), 0.0
        for _ in range(300):
            p = 1 / (1 + np.exp(-(z @ w + b)))
            w -= 0.5 * (z.T @ (p - y_train) / len(y_train) + 0.01 * w)
            b -= 0.5 * float(np.mean(p - y_train))
        return 1 / (1 + np.exp(-(zt @ w + b)))
    if model_name == "prior":  # 学習期間に多かった方の割合をそのまま言う (未来を見ない基準)
        return np.full(len(X_test), float(np.mean(y_train)))
    raise ValueError("unknown model %r" % model_name)


def walk_forward(panel, test_start, model_name="lgbm", test_symbols=None, min_train=2000):
    """月ごとに学習し直して test_start 以降の各日を予測する。戻り値は {行番号: 上がる確率}。"""
    np = _np()
    valid = ~np.isnan(panel.y)
    in_test = valid & (panel.dates >= test_start)
    if test_symbols is not None:
        in_test &= np.isin(panel.symbols, list(test_symbols))
    months = sorted({d[:7] for d in panel.dates[in_test]})
    probs = np.full(len(panel.y), np.nan)
    for m in months:
        cutoff = m + "-01"
        train = valid & (panel.label_end < cutoff) & (panel.label_end != "")
        test = in_test & (np.char.startswith(panel.dates.astype(str), m))
        if train.sum() < min_train or not test.any():
            continue
        probs[test] = _fit_predict(model_name, panel.X[train], panel.y[train], panel.X[test])
    return probs


def score(panel, probs, symbols=None):
    """銘柄ごとの的中率と基準。基準は、その検証期間に多かった方 (上がる/下がる) を毎日言い続けた場合の的中率。"""
    np = _np()
    out = {}
    done = ~np.isnan(probs)
    for sym in (symbols if symbols is not None else sorted(set(panel.symbols[done]))):
        m = done & (panel.symbols == sym)
        n = int(m.sum())
        if n == 0:
            continue
        y, p, fwd = panel.y[m], probs[m], panel.fwd[m]
        ups = float(y.sum())
        pred_up = p > 0.5
        acc = float(np.mean(pred_up == (y == 1)))
        base = max(ups, n - ups) / n
        eff = max(1.0, n / panel.horizon)  # 先の期間が重なるので、独立な答え合わせの数はおよそ n / horizon
        out[sym] = {
            "days": n, "accuracy": acc, "baseline": base, "base_rate": ups / n,
            "edge": acc - base, "stderr": math.sqrt(max(acc * (1 - acc), 1e-9) / eff),
            "pred_up_share": float(pred_up.mean()),
            "fwd_when_up": float(np.mean(fwd[pred_up])) if pred_up.any() else None,
            "fwd_when_down": float(np.mean(fwd[~pred_up])) if (~pred_up).any() else None,
            "start_date": str(panel.dates[m][0]), "end_date": str(panel.dates[m][-1]),
        }
    return out


def pooled(results):
    """銘柄をまとめた的中率と、銘柄ごとの基準を日数で重み付けした基準。"""
    n = sum(r["days"] for r in results.values())
    if not n:
        return None
    acc = sum(r["accuracy"] * r["days"] for r in results.values()) / n
    base = sum(r["baseline"] * r["days"] for r in results.values()) / n
    return {"days": n, "accuracy": acc, "baseline": base, "edge": acc - base}


def load_universe(symbols, cache=".cache", period="10y"):
    """銘柄と市場指標の日足を集める。取れなかった銘柄は飛ばして、その名前を返す。"""
    series, failed = [], []
    for sym in symbols:
        try:
            bars = data.load_or_fetch(sym, cache, period)
            if len(bars) > 300:
                series.append(Series(sym, bars))
            else:
                failed.append(sym)
        except Exception:
            failed.append(sym)
    ctx = {}
    for sym in CONTEXT:
        try:
            ctx[sym] = Series(sym, data.load_or_fetch(sym, cache, period))
        except Exception:
            failed.append(sym)
    return series, ctx, failed


def predict_latest(panel, series, model_name="lgbm"):
    """今日 (最新の終値) 時点の予測。答えが出ている行すべてで学習する。"""
    np = _np()
    valid = ~np.isnan(panel.y)
    probs = {}
    latest_rows = []
    for s in series:
        idx = np.where(panel.symbols == s.symbol)[0]
        if len(idx):
            latest_rows.append(idx[-1])
    if not latest_rows:
        return probs
    p = _fit_predict(model_name, panel.X[valid], panel.y[valid], panel.X[latest_rows])
    for row, prob in zip(latest_rows, p):
        probs[str(panel.symbols[row])] = (float(prob), str(panel.dates[row]))
    return probs


OUTLOOK_HORIZON = 20
# 「80%の確率でこの範囲」(range80)。モデルの予測と、直近120日・250日のブレの3つの幾何平均に掛け目を掛ける。
# 区間スコア (幅が狭いほど良く、はみ出すと罰点) で比べると、モデルだけより 20日先で約3%、5日先で約1.5% 良かった
# (2022年6月〜。前半・後半のどちらでも悪くならない)。株価は正規分布より大きく動く日が多いので掛け目は 1.28 より大きい。
# 半導体株はまとめて大きく動くことがあるので掛け目を分ける。掛け目は 2019年6月〜2022年5月の予測の実績で決めた。
RANGE80 = {20: {"semi": 1.27, "other": 1.20}, 5: {"semi": 1.32, "other": 1.27}}
SEMICONDUCTORS = {"NVDA", "MU", "MRVL", "AMD", "AVGO", "TSM", "AMAT", "LRCX", "KLAC", "INTC", "QCOM", "ASML",
                  "8035.T", "6857.T", "285A.T", "6146.T", "6920.T", "6723.T"}


def _range80_factor(symbol, horizon):
    k = RANGE80.get(horizon, RANGE80[20])
    return k["semi"] if symbol in SEMICONDUCTORS else k["other"]


def _long_vols(s):
    """各日の直近120日と250日の日々の騰落率の標準偏差 (足りなければ NaN)。"""
    np = _np()
    r = np.nan_to_num(_ret(s.close, 1))
    return _std(r, 120), _std(r, 250)


def blend_sigma(model_daily, v120, v250):
    """モデルの1日あたりのブレと、直近120日・250日のブレの幾何平均。長い方が無ければある分だけで。"""
    np = _np()
    parts = np.array([model_daily, v120, v250], dtype=float)
    ok = np.isfinite(parts) & (parts > 0)
    return float(np.exp(np.log(parts[ok]).mean())) if ok.any() else float("nan")


def range80(s, model_move, horizon):
    """銘柄 s の先 horizon 日の 80% の範囲 (騰落率)。model_move は predict_move の値 (±1σ)。"""
    v120, v250 = _long_vols(s)
    daily = blend_sigma(model_move / horizon ** 0.5, v120[-1], v250[-1])
    return daily * horizon ** 0.5 * _range80_factor(s.symbol, horizon)


def _vol_series(s, horizon):
    """直近 horizon 日の日々の騰落率の標準偏差と、先 horizon 日の同じ値 (まだ分からなければ NaN)。"""
    np = _np()
    past = _std(np.nan_to_num(_ret(s.close, 1)), horizon)
    future = np.full(len(past), np.nan)
    future[:len(past) - horizon] = past[horizon:]
    return past, future


def predict_move(panel, series, targets, horizon, warmup=120):
    """先 horizon 日の値動きの大きさを数値で予測し、{銘柄: ±1標準偏差の騰落率} を返す。

    直近 horizon 日のブレから何割変わるかを LightGBM (回帰) で当てる。2022年6月〜の検証では、
    予測の誤差が直近のブレをそのまま使う場合の 37% から 29% に減った。
    """
    np = _np()
    import lightgbm
    past = np.concatenate([_vol_series(s, horizon)[0][warmup:] for s in series])
    future = np.concatenate([_vol_series(s, horizon)[1][warmup:] for s in series])
    ok = (past > 0) & (future > 0)
    with np.errstate(all="ignore"):
        y = np.log(future) - np.log(past)
    params = dict(LGBM_PARAMS, objective="regression_l1", seed=0, num_threads=0)
    rounds = params.pop("n_estimators")
    model = lightgbm.train(params, lightgbm.Dataset(panel.X[ok], label=y[ok]), num_boost_round=rounds)
    out = {}
    for s in targets:
        idx = np.where(panel.symbols == s.symbol)[0]
        if len(idx) and past[idx[-1]] > 0:
            daily = past[idx[-1]] * float(np.exp(model.predict(panel.X[idx[-1:]])[0]))
            out[s.symbol] = daily * horizon ** 0.5
    return out


def move_backtest(panel, series, targets, horizon, start, warmup=120):
    """値動きの幅の予測を start 以降で月ごとに作り直して答え合わせする。

    {銘柄: {"days": 日数, "within80": 80%の範囲 (range80) に実際の騰落率が収まった割合}}。80% に近いほど幅の予測が正直。
    キオクシアのように、全体の傾向に引っぱられて幅を小さめに出しがちな銘柄を見分けるため。
    """
    np = _np()
    import lightgbm
    past = np.concatenate([_vol_series(s, horizon)[0][warmup:] for s in series])
    future = np.concatenate([_vol_series(s, horizon)[1][warmup:] for s in series])
    fwd = np.concatenate([np.append(s.close[horizon:] / s.close[:-horizon] - 1, np.full(horizon, np.nan))[warmup:]
                          for s in series])
    v120 = np.concatenate([_long_vols(s)[0][warmup:] for s in series])
    v250 = np.concatenate([_long_vols(s)[1][warmup:] for s in series])
    ok = (past > 0) & (future > 0)
    with np.errstate(all="ignore"):
        y = np.log(future) - np.log(past)
    params = dict(LGBM_PARAMS, objective="regression_l1", seed=0, num_threads=0)
    rounds = params.pop("n_estimators")
    names = {s.symbol for s in targets}
    want = np.isin(panel.symbols, list(names)) & (panel.dates >= start) & ok & np.isfinite(fwd)
    hit = np.full(len(y), np.nan)
    for m in sorted({d[:7] for d in panel.dates[want]}):
        te = want & np.char.startswith(panel.dates.astype(str), m)
        tr = ok & (panel.label_end < m + "-01") & (panel.label_end != "")
        bst = lightgbm.train(params, lightgbm.Dataset(panel.X[tr], label=y[tr]), num_boost_round=rounds)
        model = past[te] * np.exp(bst.predict(panel.X[te]))
        for j, i in enumerate(np.where(te)[0]):
            band = (blend_sigma(model[j], v120[i], v250[i]) * horizon ** 0.5
                    * _range80_factor(str(panel.symbols[i]), horizon))
            hit[i] = abs(fwd[i]) <= band
    out = {}
    for sym in names:
        k = (panel.symbols == sym) & np.isfinite(hit)
        if k.sum():
            out[sym] = {"days": int(k.sum()), "within80": round(float(hit[k].mean()), 4)}
    return out


def outlook(symbols, cache=".cache", period="10y", horizon=OUTLOOK_HORIZON, backtest_from=None,
            next_earnings=None):
    """監視銘柄ごとに「先 horizon 営業日の値動きが直近 horizon 日より大きくなるか」を予測する。

    上げ下げの予測は検証で基準を超えなかったが、値動きの大きさは超えたので、こちらを出す。
    成績は直近1年 (backtest_from 以降) のウォークフォワードで答え合わせしたもの。
    米国株は決算発表日 (SEC) も材料に使う。next_earnings は {銘柄: "YYYY-MM-DD"} の次の決算日。
    """
    np = _np()
    universe = list(symbols) + [s for s in EXTRA_UNIVERSE if s not in symbols]
    series, ctx, _ = load_universe(universe, cache, period)
    from . import earnings as earn
    try:
        past = earn.fetch_earnings(universe, cache)
    except Exception:
        past = {}
    dates = {sym: earn.with_next(d, (next_earnings or {}).get(sym)) for sym, d in past.items()}
    for s in series:  # 日本株は出来高から推定した予定日
        if market_of(s.symbol) == "jp":
            est = earn.estimate_japan(list(s.dates), list(s.volume), next_date=(next_earnings or {}).get(s.symbol))
            if est:
                dates[s.symbol] = est
    pan = Panel(series, ctx, horizon=horizon, target="volatility", earnings=dates)
    if backtest_from is None:
        backtest_from = (datetime.date.today() - datetime.timedelta(days=365)).isoformat()
    stats = score(pan, walk_forward(pan, backtest_from, "lgbm", test_symbols=symbols), symbols)
    mine = [s for s in series if s.symbol in symbols]
    by_sym = {s.symbol: s for s in series}
    latest = predict_latest(pan, mine)
    moves = predict_move(pan, series, mine, horizon)
    week = Panel(series, ctx, horizon=5, target="volatility", earnings=dates)
    moves_1w = predict_move(week, series, mine, 5)
    try:
        move_bt = move_backtest(pan, series, mine, horizon, backtest_from)
    except Exception:
        move_bt = {}
    # 米国株は次の決算の日の値動きの目安も出す (SEC の過去の決算日から)
    closes = {s.symbol: (list(s.dates), [float(x) for x in s.close]) for s in series if s.symbol in past}
    ratio = earn.pool_ratio(closes, past)
    out = {}
    for sym in symbols:
        if sym not in latest:
            continue
        prob, as_of = latest[sym]
        bt = stats.get(sym, {})
        out[sym] = {
            "target": "volatility", "horizon": horizon,
            "label": "今後%d営業日の値動きの大きさ (直近%d日と比べて)" % (horizon, horizon),
            "prediction": "大きくなりそう" if prob > 0.5 else "落ち着きそう",
            "probBigger": round(prob, 4), "asOf": as_of,
            # 先 horizon 日の値動きの目安 (±1標準偏差)。過去の検証ではおよそ3回に2回この幅に収まった
            "expectedMove": None if sym not in moves else round(moves[sym], 4),
            "expectedMove1w": None if sym not in moves_1w else round(moves_1w[sym], 4),  # 先5営業日の目安
            # 80%の確率で収まる範囲 (騰落率)。range80=0.3 なら -30%〜+30%
            "range80": None if sym not in moves else round(range80(by_sym[sym], moves[sym], horizon), 4),
            "range80_1w": None if sym not in moves_1w else round(range80(by_sym[sym], moves_1w[sym], 5), 4),
            # 直近1年の答え合わせ: range80 に実際の騰落率が収まった割合 (80% に近いほど正直、低いと幅が小さすぎ)
            "rangeBacktest": move_bt.get(sym),
            "nextEarnings": dates[sym][-1] if sym in dates else (next_earnings or {}).get(sym),
            # 次の決算の日 (前日の終値→翌日の終値) の動きの目安。typical は半分の確率でこれ以内、range80 は80%
            "earningsMove": (earn.earnings_move(*closes[sym], past[sym], ratio) if sym in closes and past.get(sym)
                             else None),
            "backtest": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in bt.items()
                         if k in ("days", "accuracy", "baseline", "start_date", "end_date")},
        }
    return out


# ---- 日本株の今朝の予報 ----
# 日本の寄り付き前 (朝) には、前の晩の米国市場が引けている。その動きで「今日の終値が昨日の終値より上か」を予報する。
# 2022年6月〜の検証で日本株16銘柄 58.9% (基準 52.0%)、東京エレクトロン 64%・アドバンテスト 66%。
# ただし寄り付き→引けでは基準と同じ (前夜の動きは寄り付きの値段に織り込まれる) なので、売買の判断には使えない。
OVERNIGHT = ["^GSPC", "^SOX", "^VIX", "NVDA", "AMAT", "LRCX"]  # ドル円は日足の締めが朝8時ごろで、朝の時点では未確定なので使わない


def _next_dates(s):
    """各行の「次の日本の営業日」。最後の行は次の平日。"""
    nd = _np().empty(len(s.dates), dtype=s.dates.dtype)
    nd[:-1] = s.dates[1:]
    last = datetime.date.fromisoformat(s.dates[-1]) + datetime.timedelta(days=1)
    while last.weekday() >= 5:
        last += datetime.timedelta(days=1)
    nd[-1] = last.isoformat()
    return nd


def overnight_features(s, us):
    """i 日目の行に、i+1 日目の寄り付き前に引けている米国の値動き (i 日目の夜の取引) を付ける。"""
    nd = _next_dates(s)
    f = {}
    for sym, u in us.items():
        idx = _asof(u.dates, nd, strict=True)
        name = "on_" + sym.strip("^").lower()
        f[name] = _take(_ret(u.close, 1), idx)
        if sym in ("^SOX", "^GSPC"):
            f[name + "_2"] = _take(_ret(u.close, 2), idx)
    return f


def predict_range_today(pan, series, targets, warmup=120):
    """今日の高値と安値の幅 (log(高値/安値)) を予測する。{銘柄: (今日の目安, 直近20日の平均)}。
    効いているのは主にふだんの材料 (最近のブレ・曜日など) で、前夜の米国を足した効果は小さい (誤差 34.5%→34.2%)。"""
    np = _np()
    import lightgbm
    rng = np.concatenate([np.append(np.log(s.high[1:] / s.low[1:]), np.nan)[warmup:] for s in series])
    base = np.concatenate([_mean(np.log(s.high / s.low), 20)[warmup:] for s in series])
    ok = np.isfinite(rng) & (rng > 0) & np.isfinite(base) & (base > 0)
    y = np.where(ok, np.log(np.where(ok, rng, 1) / np.where(ok, base, 1)), np.nan)
    params = dict(LGBM_PARAMS, objective="regression_l1", seed=0, num_threads=0)
    rounds = params.pop("n_estimators")
    model = lightgbm.train(params, lightgbm.Dataset(pan.X[ok], label=y[ok]), num_boost_round=rounds)
    out = {}
    for sym in targets:
        idx = np.where(pan.symbols == sym)[0]
        if len(idx) and base[idx[-1]] > 0:
            b = float(base[idx[-1]])
            out[sym] = (round(float(np.expm1(b * np.exp(model.predict(pan.X[idx[-1:]])[0]))), 4), round(float(np.expm1(b)), 4))
    return out


def morning_japan(symbols, cache=".cache", period="10y", backtest_from=None):
    """日本株ごとに「今日の終値が前の営業日の終値より上か」の確率を、前夜の米国市場から出す。

    前夜の米国市場がまだ引けていない (最新の日本の終値より後の米国の取引が無い) ときは出さない。
    """
    np = _np()
    jp = [s for s in symbols if market_of(s) == "jp"]
    if not jp:
        return {}
    universe = jp + [s for s in EXTRA_UNIVERSE if market_of(s) == "jp" and s not in jp]
    series, ctx, _ = load_universe(universe, cache, period)
    us = {}
    for sym in OVERNIGHT:
        try:
            us[sym] = ctx[sym] if sym in ctx else Series(sym, data.load_or_fetch(sym, cache, period))
        except Exception:
            pass
    pan = Panel(series, ctx, horizon=1, target="direction", extra_features=lambda s: overnight_features(s, us))
    if backtest_from is None:
        backtest_from = (datetime.date.today() - datetime.timedelta(days=365)).isoformat()
    stats = score(pan, walk_forward(pan, backtest_from, "lgbm", test_symbols=jp, min_train=1000), jp)
    latest = predict_latest(pan, [s for s in series if s.symbol in jp])
    us_last = max(u.dates[-1] for u in us.values()) if us else ""
    try:
        ranges = predict_range_today(pan, series, jp)
    except Exception:
        ranges = {}
    out = {}
    for sym in jp:
        if sym not in latest:
            continue
        prob, as_of = latest[sym]
        if us_last < as_of:  # 日本の最新の終値のあとの米国の取引がまだ終わっていない
            continue
        bt = stats.get(sym, {})
        out[sym] = {
            "label": "今日の終値が %s の終値より上か (前夜の米国市場から)" % as_of,
            "probUp": round(prob, 4), "direction": "上昇" if prob > 0.5 else "下落",
            "baseClose": as_of, "usSession": us_last,
            "note": "前夜の動きは寄り付きの値段にほぼ織り込まれるので、寄り付きで買って儲かるという意味ではありません。",
            # 今日の高値と安値の幅の目安 (騰落率) と、直近20日の平均の幅。2022年6月〜の検証で誤差 38.3%→34.2% (平均の幅をそのまま使う場合と比べて)
            "rangeToday": ranges.get(sym, (None, None))[0], "usualRange": ranges.get(sym, (None, None))[1],
            "backtest": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in bt.items()
                         if k in ("days", "accuracy", "baseline", "start_date", "end_date")},
        }
    return out
