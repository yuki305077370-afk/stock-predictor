"""過去の決算発表日 (米国株のみ)。

SEC EDGAR に出される 8-K の項目 2.02 (Results of Operations) の提出日を決算発表日とみなす。
日本株や外国企業 (TSM, ASML など) は取れないので空のまま。
次の決算日は ATLAS の data.json (Yahoo の nextEarnings) を使い、無ければ前回から91日後と見積もる。
"""
import datetime
import json
import time
import urllib.request
from pathlib import Path

# SEC は連絡先入りの User-Agent を求めるが、個人の情報は入れない
HEADERS = {"User-Agent": "stock-predictor research-tool admin@example.com", "Accept-Encoding": "identity"}
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/%s"


def _get(url):
    time.sleep(0.2)  # SEC の上限 (毎秒10回) より十分ゆっくり
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as res:
        return json.load(res)


def parse_submissions(blocks, since="2015-01-01"):
    dates = set()
    for b in blocks:
        for form, items, day in zip(b["form"], b["items"], b["filingDate"]):
            if form == "8-K" and "2.02" in (items or "") and day >= since:
                dates.add(day)
    return sorted(dates)


def fetch_earnings(symbols, cache_dir=".cache", max_age_days=7, getter=_get):
    """{銘柄: [決算発表日, ...]}。米国株以外と取れなかった銘柄は入らない。キャッシュは1週間使い回す。"""
    path = Path(cache_dir) / "earnings_sec.json" if cache_dir else None
    cached = {}
    if path and path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        age = datetime.date.today() - datetime.date.fromisoformat(cached.get("updated", "2000-01-01"))
        if age.days <= max_age_days and all(s in cached["dates"] or s.endswith(".T") or s in cached.get("missing", [])
                                            for s in symbols):
            return {s: cached["dates"][s] for s in symbols if s in cached["dates"]}
    wanted = [s for s in symbols if not s.endswith(".T") and not s.startswith("^")]
    out, missing = {}, []
    try:
        ciks = {v["ticker"]: v["cik_str"] for v in getter(TICKERS_URL).values()}
    except Exception:
        return {s: cached.get("dates", {})[s] for s in symbols if s in cached.get("dates", {})}
    for sym in wanted:
        try:
            first = getter(SUBMISSIONS_URL % ("CIK%010d.json" % ciks[sym]))
            blocks = [first["filings"]["recent"]] + [getter(SUBMISSIONS_URL % f["name"])
                                                     for f in first["filings"].get("files", [])]
            dates = parse_submissions(blocks)
            if dates:
                out[sym] = dates
            else:
                missing.append(sym)
        except Exception:
            missing.append(sym)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"updated": datetime.date.today().isoformat(), "dates": out,
                                    "missing": missing}), encoding="utf-8")
    return out


def with_next(dates, next_date=None, today=None):
    """過去の決算日に、次の決算日 (分かっていればそれ、無ければ前回の91日後) を足す。"""
    if not dates:
        return dates
    today = today or datetime.date.today().isoformat()
    nxt = next_date
    if not nxt or nxt <= dates[-1]:
        nxt = (datetime.date.fromisoformat(dates[-1]) + datetime.timedelta(days=91)).isoformat()
        while nxt < today:
            nxt = (datetime.date.fromisoformat(nxt) + datetime.timedelta(days=91)).isoformat()
    return dates + [nxt]


# 日本株の決算シーズン (3月決算が多い)。この期間で出来高が一番増えた日を「決算の翌日」とみなす
JP_WINDOWS = [("01-20", "02-20"), ("04-20", "05-20"), ("07-20", "08-20"), ("10-20", "11-20")]


def estimate_japan(dates, volumes, today=None, next_date=None):
    """日本株の決算日の予定を、出来高から推定する。

    過去の決算日は無料で取れないので、決算シーズンごとに出来高が平常 (直前60日の中央値) の2倍を超えて
    一番増えた日の前の営業日を決算日とみなす。そのまま使うと「荒れた日を選んだ」ことになり未来の答えが混ざるので、
    1年前の推定日 + 364日を、その時点で分かっている予定日として返す。今日より後は next_date (ATLAS の次回決算日) があればそれを使う。
    2022年6月〜の検証で、決算をはさむ20日先の幅の誤差が 32.0% から 30.1% に減った。
    """
    import statistics
    today = today or datetime.date.today().isoformat()
    found = []
    years = sorted({d[:4] for d in dates})
    for y in years:
        for a, b in JP_WINDOWS:
            best, best_ratio = None, 2.0
            for i, d in enumerate(dates):
                if not ("%s-%s" % (y, a) <= d <= "%s-%s" % (y, b)) or i < 61 or i < 1:
                    continue
                med = statistics.median(volumes[i - 60:i])
                if med > 0 and volumes[i] / med > best_ratio:
                    best, best_ratio = i, volumes[i] / med
            if best is not None:
                found.append(dates[best - 1])
    projected = sorted((datetime.date.fromisoformat(d) + datetime.timedelta(days=364)).isoformat() for d in found)
    past = [d for d in projected if d <= today]
    if next_date and next_date > today:
        return past + [next_date]
    return past + [d for d in projected if d > today][:1]
