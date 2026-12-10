"""ニュース見出しの取得と、ごく簡単な強気・弱気の判定。

取得先は ATLAS の株価ウォッチと同じ Google ニュースの RSS。
判定は単語の出現数で数えるだけなので、参考程度に使う。バックテストには使っていない
(過去のニュースをさかのぼって集められないため)。
"""
import email.utils
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

POSITIVE = ["上方修正", "最高益", "増益", "増収", "好調", "急伸", "反発", "上昇", "高値", "買い", "増配",
            "自社株買い", "提携", "受注", "beat", "beats", "surge", "soar", "jump", "rally", "upgrade",
            "record", "strong", "raises", "buyback", "gain", "rise", "rises"]
NEGATIVE = ["下方修正", "減益", "減収", "赤字", "急落", "下落", "安値", "売り", "減配", "懸念", "不正",
            "訴訟", "規制", "miss", "misses", "plunge", "drop", "fall", "falls", "downgrade", "weak",
            "cut", "cuts", "lawsuit", "probe", "delay", "slump", "loss"]


def fetch_news(query, limit=10, lang="ja"):
    params = ({"q": query + " 株 when:7d", "hl": "ja", "gl": "JP", "ceid": "JP:ja"} if lang == "ja"
              else {"q": query + " stock when:7d", "hl": "en-US", "gl": "US", "ceid": "US:en"})
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as res:
        return parse_rss(res.read())[:limit]


def parse_rss(xml_bytes):
    news = []
    for item in ET.fromstring(xml_bytes).iter("item"):
        source = item.findtext("source") or ""
        title = item.findtext("title") or ""
        if source and title.endswith(" - " + source):
            title = title[:-len(source) - 3]
        pub = item.findtext("pubDate")
        news.append({"title": title, "url": item.findtext("link") or "", "source": source,
                     "time": email.utils.parsedate_to_datetime(pub).timestamp() if pub else 0})
    return sorted(news, key=lambda n: n["time"], reverse=True)


def _count(text, words):
    lower = text.lower()
    total = 0
    for w in words:
        if w.isascii():
            total += sum(1 for token in _tokens(lower) if token == w)
        else:
            total += lower.count(w)
    return total


def _tokens(text):
    word = ""
    for ch in text:
        if ch.isascii() and ch.isalnum():
            word += ch
        else:
            if word:
                yield word
            word = ""
    if word:
        yield word


def headline_score(title):
    """+1 (強気) 〜 -1 (弱気)。手がかりがなければ 0。"""
    pos, neg = _count(title, POSITIVE), _count(title, NEGATIVE)
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


def sentiment(headlines):
    """見出しのリストの平均スコアと件数。"""
    titles = [h["title"] if isinstance(h, dict) else h for h in headlines]
    scores = [headline_score(t) for t in titles]
    return {"score": sum(scores) / len(scores) if scores else 0.0, "count": len(scores),
            "positive": sum(s > 0 for s in scores), "negative": sum(s < 0 for s in scores)}
