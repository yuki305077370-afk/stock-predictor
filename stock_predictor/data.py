"""株価の日足を取得・保存する。

ATLAS の株価ウォッチ (server.py / brief.py) と同じ Yahoo Finance のチャート API を使う。
標準ライブラリのみで動く。
"""
import csv
import datetime
import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/%s?range=%s&interval=1d"


@dataclass(frozen=True)
class Bar:
    date: str  # 取引所の現地日付 (YYYY-MM-DD)
    open: float
    high: float
    low: float
    close: float
    volume: float


def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as res:
        return json.load(res)


def parse_chart(payload, now=None):
    """チャート API の応答を Bar のリストにする。値が欠けた日と、取引中でまだ確定していない当日分は捨てる。"""
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise ValueError(chart["error"].get("description") or str(chart["error"]))
    result = chart["result"][0]
    offset = datetime.timedelta(seconds=result["meta"].get("gmtoffset", 0))
    session = (result["meta"].get("currentTradingPeriod") or {}).get("regular") or {}
    now = time.time() if now is None else now
    in_session = session.get("start", 0) <= now < session.get("end", 0)
    quote = result["indicators"]["quote"][0]
    adjusted = (result["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    bars = []
    for i, ts in enumerate(result.get("timestamp") or []):
        o, h, l, c = (quote[k][i] for k in ("open", "high", "low", "close"))
        if None in (o, h, l, c) or (in_session and ts >= session["start"]):
            continue
        # 分割・配当で途切れないよう、調整後終値があればそれに合わせて全体を補正する
        ratio = adjusted[i] / c if adjusted and adjusted[i] and c else 1.0
        day = (datetime.datetime.fromtimestamp(ts, datetime.timezone.utc) + offset).date().isoformat()
        bars.append(Bar(day, o * ratio, h * ratio, l * ratio, c * ratio, quote["volume"][i] or 0))
    # 同じ日付が重なったら新しい方を残す (取引中の当日分が二重に来ることがある)
    by_date = {b.date: b for b in bars}
    if not in_session:
        latest = _closed_bar_from_meta(result["meta"], offset)
        if latest and (not by_date or latest.date > max(by_date)):
            by_date[latest.date] = latest
    return [by_date[d] for d in sorted(by_date)]


def _closed_bar_from_meta(meta, offset):
    """引け後しばらくは日足の値が空のままなので、確定した現在値 (meta) で最新の足を作る。

    ATLAS の brief.py と同じ補い方。朝の自動実行で前日の終値が抜けるのを防ぐ。
    """
    price, market_time = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
    if price is None or market_time is None:
        return None
    day = (datetime.datetime.fromtimestamp(market_time, datetime.timezone.utc) + offset).date().isoformat()
    high = meta.get("regularMarketDayHigh") or price
    low = meta.get("regularMarketDayLow") or price
    open_ = meta.get("regularMarketOpen") or price
    return Bar(day, open_, max(high, open_, price), min(low, open_, price), price,
               meta.get("regularMarketVolume") or 0)


def fetch_history(symbol, period="2y", fetcher=fetch_json):
    url = CHART_URL % (urllib.parse.quote(symbol, safe=""), period)
    return parse_chart(fetcher(url))


def save_csv(bars, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "open", "high", "low", "close", "volume"])
        for b in bars:
            writer.writerow([b.date, b.open, b.high, b.low, b.close, b.volume])


def load_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return [Bar(r["date"], float(r["open"]), float(r["high"]), float(r["low"]),
                    float(r["close"]), float(r["volume"] or 0)) for r in csv.DictReader(f)]


def load_or_fetch(symbol, cache_dir=None, period="2y", fetcher=fetch_json):
    """キャッシュがあれば今日の分だけ使い回し、なければ取得して保存する。"""
    if cache_dir is None:
        return fetch_history(symbol, period, fetcher)
    path = Path(cache_dir) / ("%s_%s.csv" % (symbol.replace("^", "_"), period))
    if path.exists() and datetime.date.fromtimestamp(path.stat().st_mtime) == datetime.date.today():
        return load_csv(path)
    bars = fetch_history(symbol, period, fetcher)
    save_csv(bars, path)
    return bars
