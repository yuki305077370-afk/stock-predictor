"""日本株の次の配当落ち日と、その日に株価が下がる幅の目安。

配当の権利が落ちる日 (配当落ち日) は、配当の分だけ株価が安く始まるのが普通で、
予測とは関係なく「前の日より下がる」ことがほぼ決まっている。
Kaggle の東証の株価予測コンペ (JPX, 2022年) でも、配当落ちの日の銘柄を
いちばん下がる側に置くだけで上位 (4位) に入った解法があった。

日足 (data.py) は配当で途切れないよう調整済みなので、この下げは学習にも答え合わせにも出てこない。
一方で ATLAS や証券会社のアプリでは前日比のマイナスとして見えるので、前もって知らせる。

過去の配当落ちの日付と金額は Yahoo Finance のチャート API (events=div) から取る。
次の日付は、去年の同じ月に落ちた日から推定する (権利確定日が月末なら、月末から2営業日目)。
祝日は主なものしか入れていないので、あくまで目安。
"""
import datetime
import json
import urllib.parse
from pathlib import Path

from . import data

DIV_URL = "https://query1.finance.yahoo.com/v8/finance/chart/%s?range=3y&interval=1mo&events=div"

# 東証が休みになる主な日 (振替休日や移動する祝日は入れていない)
_HOLIDAYS = {(1, 1), (1, 2), (1, 3), (2, 11), (2, 23), (4, 29), (5, 3), (5, 4), (5, 5),
             (8, 11), (11, 3), (11, 23), (12, 31)}


def parse_dividends(payload):
    """チャート API の応答から [(配当落ち日 'YYYY-MM-DD', 1株あたりの金額)] を古い順に返す。"""
    result = payload["chart"]["result"][0]
    offset = datetime.timedelta(seconds=result["meta"].get("gmtoffset", 0))
    events = (result.get("events") or {}).get("dividends") or {}
    out = []
    for ev in events.values():
        if ev.get("date") is None or not ev.get("amount"):
            continue
        day = (datetime.datetime.fromtimestamp(ev["date"], datetime.timezone.utc) + offset).date()
        out.append((day.isoformat(), float(ev["amount"])))
    return sorted(out)


def fetch_dividends(symbol, cache_dir=None, fetcher=None):
    """配当落ちの記録を取る。キャッシュがあればその日のうちは使い回す。"""
    path = Path(cache_dir) / ("div_%s.json" % symbol.replace("^", "_")) if cache_dir else None
    if path and path.exists() and datetime.date.fromtimestamp(path.stat().st_mtime) == datetime.date.today():
        return [tuple(x) for x in json.loads(path.read_text(encoding="utf-8"))]
    divs = parse_dividends((fetcher or data.fetch_json)(DIV_URL % urllib.parse.quote(symbol, safe="")))
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(divs), encoding="utf-8")
    return divs


def is_business_day(d):
    return d.weekday() < 5 and (d.month, d.day) not in _HOLIDAYS


def _prev_business_day(d):
    d -= datetime.timedelta(days=1)
    while not is_business_day(d):
        d -= datetime.timedelta(days=1)
    return d


def _last_day(year, month):
    nxt = datetime.date(year + month // 12, month % 12 + 1, 1)
    return nxt - datetime.timedelta(days=1)


def ex_date_for(year, month, day_of_month=None):
    """その月の配当落ち日の目安。

    day_of_month が None なら権利確定日が月末の場合で、月の最後の営業日の1営業日前
    (受け渡しが2営業日後なので、権利付き最終日は最後の営業日の2営業日前、その翌営業日が落ちる日)。
    それ以外は去年と同じ日付 (休みなら前の営業日)。
    """
    if day_of_month is None:
        last = _last_day(year, month)
        while not is_business_day(last):
            last -= datetime.timedelta(days=1)
        return _prev_business_day(last)
    d = datetime.date(year, month, min(day_of_month, _last_day(year, month).day))
    return d if is_business_day(d) else _prev_business_day(d)


def business_days_between(start, end):
    """start の翌日から end までの営業日の数 (end が翌営業日なら 1)。"""
    n, d = 0, start
    while d < end:
        d += datetime.timedelta(days=1)
        n += is_business_day(d)
    return n


def next_ex_dividend(divs, last_close, today=None):
    """次の配当落ち日の目安。{exDate, amount, dropPct, businessDaysUntil} か None。

    divs は parse_dividends の結果。直近13か月に落ちた月ごとに、まだ来ていない次の回を推定し、
    いちばん近いものを返す。金額は前回のその月の金額をそのまま使う (増配・減配は反映しない)。
    """
    today = today or datetime.date.today()
    recent = [(datetime.date.fromisoformat(d), a) for d, a in divs
              if (today - datetime.date.fromisoformat(d)).days <= 400]
    if not recent or not last_close:
        return None
    for d, amount in recent:
        if d == today:  # 今日がその日 (Yahoo には当日のうちに載る)
            return {"exDate": d.isoformat(), "amount": amount, "dropPct": amount / last_close,
                    "businessDaysUntil": 0}
    by_month = {}
    for d, a in recent:  # 古い順なので、同じ月は新しい方で上書きされる
        by_month[d.month] = (d, a)
    seen = {(d.year, d.month) for d, _ in recent}
    best = None
    for month, (d, amount) in by_month.items():
        dom = None if _last_day(d.year, d.month).day - d.day <= 7 else d.day
        for year in (today.year, today.year + 1):
            if (year, month) in seen:
                continue
            ex = ex_date_for(year, month, dom)
            if ex >= today:
                if best is None or ex < best[0]:
                    best = (ex, amount)
                break
    if best is None:
        return None
    ex, amount = best
    return {"exDate": ex.isoformat(), "amount": amount, "dropPct": amount / last_close,
            "businessDaysUntil": business_days_between(today, ex)}
