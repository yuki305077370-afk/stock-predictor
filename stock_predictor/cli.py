"""コマンドライン。

  python -m stock_predictor fetch NVDA --out data/NVDA.csv
  python -m stock_predictor backtest NVDA [--model all] [--csv data/NVDA.csv]
  python -m stock_predictor predict NVDA 4661.T [--model logistic] [--news]
  python -m stock_predictor watchlist --atlas C:\\Users\\<you>\\株価 [--write] [--outlook]
  python -m stock_predictor evaluate NVDA 4661.T --target volatility --horizons 5 20
"""
import argparse
import json
import sys

from . import atlas, data, dividends, grade, news
from .backtest import run_backtest
from .models import MODELS, make_model
from .predict import predict_symbol

DISCLAIMER = "※ 過去の値動きから機械的に出した参考値です。将来の値動きを保証するものではありません。"


def _bars(args, symbol):
    if getattr(args, "csv", None):
        return data.load_csv(args.csv)
    return data.load_or_fetch(symbol, args.cache, args.period)


def pct(v):
    return "%+.1f%%" % (v * 100)


def cmd_fetch(args):
    bars = data.fetch_history(args.symbol, args.period)
    data.save_csv(bars, args.out)
    print("%s: %d 日分 (%s〜%s) を %s に保存しました" % (args.symbol, len(bars), bars[0].date, bars[-1].date, args.out))


def cmd_backtest(args):
    bars = _bars(args, args.symbol)
    names = list(MODELS) if args.model == "all" else [args.model]
    rows = [run_backtest(bars, make_model(n), start=args.start, cost_bps=args.cost,
                         allow_short=args.short) for n in names]
    if args.json:
        print(json.dumps([r.summary() for r in rows], ensure_ascii=False, indent=2))
        return
    r0 = rows[0]
    print("%s  %s〜%s  %d 営業日  (買い持ち %s)" % (args.symbol, r0.start_date, r0.end_date, r0.days,
                                               pct(r0.buy_hold_return)))
    print("%-9s %7s %7s %9s %8s %7s %6s" % ("model", "的中率", "基準", "リターン", "最大DD", "Sharpe", "売買"))
    for r in rows:
        print("%-9s %6.1f%% %6.1f%% %9s %8s %7.2f %6d" % (
            r.model, r.accuracy * 100, r.baseline * 100, pct(r.total_return), pct(-r.max_drawdown),
            r.sharpe, r.trades))
    print("基準 = 毎日同じ答え (多かった方) を言い続けた場合の的中率。的中率がこれを超えなければ予測に意味はありません。")


def _print_predictions(preds):
    for p in preds:
        if "error" in p:
            print("%-8s 取得できませんでした: %s" % (p["symbol"], p["error"]))
            continue
        bt = p["backtest"]
        line = "%-8s %s  翌営業日: %s (上がる確率 %.0f%%)  直近%d日の的中率 %.1f%% (基準 %.1f%%)" % (
            p["symbol"], p["name"], p["direction"], p["probUp"] * 100, bt["days"],
            bt["accuracy"] * 100, bt["baseline"] * 100)
        if "news" in p:
            line += "  ニュース %+.2f (%d件)" % (p["news"]["score"], p["news"]["count"])
        print(line)
        ex = p.get("exDividend")
        if ex and ex["businessDaysUntil"] <= 5:
            when = "今日" if ex["businessDaysUntil"] == 0 else "%d営業日後" % ex["businessDaysUntil"]
            print("%-8s   %s (%s ごろ) は配当落ち日: 配当 %.1f円の分、約%.1f%% 安く始まるのが普通です (損ではありません)" % (
                "", when, ex["exDate"], ex["amount"], ex["dropPct"] * 100))
    print(DISCLAIMER)


def _predict_many(args, items, news_map=None, news_query=None):
    preds = []
    for symbol, name in items:
        try:
            bars = _bars(args, symbol)
            headlines = None
            if news_map is not None and news_map.get(symbol):
                headlines = news_map[symbol]
            elif args.news:
                try:
                    headlines = news.fetch_news((news_query or {}).get(symbol) or name or symbol)
                except Exception:
                    headlines = []
            preds.append(predict_symbol(symbol, bars, args.model, headlines, name=name))
        except Exception as e:
            preds.append({"symbol": symbol, "name": name, "error": str(e)})
            continue
        _add_ex_dividend(args, preds[-1])
    return preds


def _add_ex_dividend(args, pred):
    """日本株なら、次の配当落ち日の目安を "exDividend" として足す。取れなければ何もしない。"""
    if not pred["symbol"].endswith(".T") or getattr(args, "csv", None):
        return
    try:
        ex = dividends.next_ex_dividend(dividends.fetch_dividends(pred["symbol"], args.cache), pred["close"])
    except Exception:
        return
    if ex:
        ex["dropPct"] = round(ex["dropPct"], 4)
        pred["exDividend"] = ex


def cmd_predict(args):
    preds = _predict_many(args, [(s, s) for s in args.symbols])
    if args.json:
        print(json.dumps(preds, ensure_ascii=False, indent=2))
    else:
        _print_predictions(preds)


def cmd_watchlist(args):
    watchlist, news_query = atlas.load_watchlist(args.atlas)
    news_map = atlas.load_news(args.atlas)
    args.news = not args.no_news
    preds = _predict_many(args, watchlist, news_map, news_query)
    if args.outlook:
        _add_outlook(args, preds)
    if args.json:
        print(json.dumps(preds, ensure_ascii=False, indent=2))
    else:
        _print_predictions(preds)
    if args.write:
        print("保存しました: %s" % atlas.write_predictions(args.atlas, preds))
        if args.history:
            grade.save_history(preds, args.history)  # あとで答え合わせするために残す


def cmd_grade(args):
    history = grade.load_history(args.history)
    if not history:
        print("%s に予測の記録がありません (watchlist --write のたびに記録されます)" % args.history)
        return
    tally = grade.grade(history, lambda s: data.load_or_fetch(s, args.cache, "1y"))
    print("記録 %d 日分 (%s〜%s) のうち、答えが出たものの採点" % (len(history), history[0]["date"], history[-1]["date"]))
    for key, (hit, n) in tally.items():
        print("  %s: %d / %d 回 (%.0f%%)" % (key, hit, n, 100.0 * hit / n))
    if not tally:
        print("  まだ答えが出た予測がありません")


def _add_outlook(args, preds):
    """4週間先の値動きの大きさ予測を、各銘柄の予測に "outlook" として足す (既存の項目は変えない)。"""
    try:
        from . import panel
        symbols = [p["symbol"] for p in preds if "error" not in p]
        found = panel.outlook(symbols, args.cache, "10y",
                              next_earnings=atlas.load_next_earnings(args.atlas) if getattr(args, "atlas", None) else None)
    except Exception as e:  # numpy / lightgbm が無いときなど。翌日予測はそのまま出す
        print("値動きの大きさ予測はできませんでした: %s" % e, file=sys.stderr)
        return
    for p in preds:
        if p.get("symbol") in found:
            p["outlook"] = found[p["symbol"]]
    try:
        morning = panel.morning_japan(symbols, args.cache, "10y")
    except Exception as e:
        print("日本株の今朝の予報はできませんでした: %s" % e, file=sys.stderr)
        morning = {}
    for p in preds:
        if p.get("symbol") in morning:
            p["morning"] = morning[p["symbol"]]


def cmd_evaluate(args):
    from . import panel
    symbols = list(args.symbols)
    if args.atlas:
        symbols += [s for s, _ in atlas.load_watchlist(args.atlas)[0] if s not in symbols]
    if not symbols:
        raise SystemExit("銘柄か --atlas を指定してください")
    universe = symbols + ([s for s in panel.EXTRA_UNIVERSE if s not in symbols] if not args.solo else [])
    series, ctx, failed = panel.load_universe(universe, args.cache, args.period)
    if failed:
        print("取得できなかった銘柄: %s" % ", ".join(failed))
    print("%d 銘柄で学習、%s 以降を月ごとに学習し直して予測 (対象: %s)" % (len(series), args.test_start, args.target))
    print("%-8s %-6s %4s %7s %7s %7s %6s" % ("銘柄", "model", "何日先", "的中率", "基準", "差", "日数"))
    rows = []
    for h in args.horizons:
        pan = panel.Panel(series, ctx, horizon=h, target=args.target)
        for m in args.models:
            res = panel.score(pan, panel.walk_forward(pan, args.test_start, m))
            mine = {s: res[s] for s in symbols if s in res}
            for s, r in list(mine.items()) + [("(監視計)", panel.pooled(mine)), ("(全銘柄)", panel.pooled(res))]:
                if r:
                    rows.append(dict(r, symbol=s, model=m, horizon=h))
                    print("%-8s %-6s %4d %6.1f%% %6.1f%% %+6.1f %6d" % (
                        s, m, h, r["accuracy"] * 100, r["baseline"] * 100, r["edge"] * 100, r["days"]))
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    print("基準 = 検証期間に多かった方を毎日言い続けた場合の的中率。先の期間が重なるので、何日先が長いほど偶然の振れ幅も大きくなります。")


def build_parser():
    p = argparse.ArgumentParser(prog="stock_predictor", description="株価の翌営業日方向予測とバックテスト")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--period", default="2y", help="取得期間 (1y, 2y, 5y など)")
        sp.add_argument("--cache", default=".cache", help="日足のキャッシュ先 (空文字で無効)")
        sp.add_argument("--json", action="store_true", help="JSON で出力")
        sp.add_argument("--csv", help="取得せずにこの CSV の日足を使う (動作確認用)")

    f = sub.add_parser("fetch", help="日足を CSV に保存")
    f.add_argument("symbol")
    f.add_argument("--out", required=True)
    f.add_argument("--period", default="2y")
    f.set_defaults(func=cmd_fetch)

    b = sub.add_parser("backtest", help="モデルの成績を調べる")
    b.add_argument("symbol")
    b.add_argument("--model", default="all", choices=["all"] + list(MODELS))
    b.add_argument("--start", type=int, default=120, help="何日目から検証を始めるか")
    b.add_argument("--cost", type=float, default=10.0, help="売買1回あたりの手数料 (bp)")
    b.add_argument("--short", action="store_true", help="下落予測のときは空売りする")
    common(b)
    b.set_defaults(func=cmd_backtest)

    pr = sub.add_parser("predict", help="翌営業日の方向を予測")
    pr.add_argument("symbols", nargs="+")
    pr.add_argument("--model", default="logistic", choices=list(MODELS))
    pr.add_argument("--news", action="store_true", help="ニュース見出しの強気・弱気も表示")
    common(pr)
    pr.set_defaults(func=cmd_predict)

    w = sub.add_parser("watchlist", help="ATLAS 株価ウォッチの監視銘柄をまとめて予測")
    w.add_argument("--atlas", required=True, help="brief.py がある ATLAS 株価フォルダ")
    w.add_argument("--model", default="logistic", choices=list(MODELS))
    w.add_argument("--no-news", action="store_true", help="data.json にないニュースを取りに行かない")
    w.add_argument("--write", action="store_true", help="結果を ATLAS フォルダの predictions.json に保存")
    w.add_argument("--history", default="history", help="予測の記録先 (空文字で記録しない)")
    w.add_argument("--outlook", action="store_true",
                   help="4週間先の値動きの大きさの予測も足す (numpy と lightgbm が必要)")
    common(w)
    w.set_defaults(func=cmd_watchlist)

    g = sub.add_parser("grade", help="記録した予測を実際の値動きと答え合わせ")
    g.add_argument("--history", default="history")
    g.add_argument("--cache", default=".cache")
    g.set_defaults(func=cmd_grade)

    ev = sub.add_parser("evaluate", help="複数銘柄で学習する LightGBM を何日か先についてウォークフォワード検証")
    ev.add_argument("symbols", nargs="*")
    ev.add_argument("--atlas", help="ATLAS 株価フォルダ (監視銘柄を対象に加える)")
    ev.add_argument("--target", default="direction", choices=["direction", "relative", "volatility"],
                    help="direction=上がるか / relative=指数に勝つか / volatility=値動きが大きくなるか")
    ev.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 20], help="何営業日先か")
    ev.add_argument("--models", nargs="+", default=["lgbm", "prior"], choices=["lgbm", "logit", "prior"])
    ev.add_argument("--test-start", default="2022-06-03", help="この日以降の予測で答え合わせする")
    ev.add_argument("--solo", action="store_true", help="一緒に学習させる銘柄を足さない")
    common(ev)
    ev.set_defaults(func=cmd_evaluate, period="10y")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if getattr(args, "cache", None) == "":
        args.cache = None
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows のコンソールで文字化けしないように
    args.func(args)


if __name__ == "__main__":
    main()
