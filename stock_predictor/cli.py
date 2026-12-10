"""コマンドライン。

  python -m stock_predictor fetch NVDA --out data/NVDA.csv
  python -m stock_predictor backtest NVDA [--model all] [--csv data/NVDA.csv]
  python -m stock_predictor predict NVDA 4661.T [--model logistic] [--news]
  python -m stock_predictor watchlist --atlas C:\\Users\\<you>\\株価 [--write]
"""
import argparse
import json
import sys

from . import atlas, data, news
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
    return preds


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
    if args.json:
        print(json.dumps(preds, ensure_ascii=False, indent=2))
    else:
        _print_predictions(preds)
    if args.write:
        print("保存しました: %s" % atlas.write_predictions(args.atlas, preds))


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
    common(w)
    w.set_defaults(func=cmd_watchlist)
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
