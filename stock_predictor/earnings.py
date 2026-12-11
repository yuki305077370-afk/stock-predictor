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
