"""出した予測を日付ごとに残し、あとで実際の値動きと答え合わせする。

watchlist --write のたびに history/YYYY-MM-DD.json に同じ内容を保存する (同じ日は上書き)。
grade コマンドは、答えが出た予測だけを採点する。
"""
import datetime
import json
import math
from pathlib import Path


def save_history(preds, history_dir="history", today=None):
    day = today or datetime.date.today().isoformat()
    path = Path(history_dir) / ("%s.json" % day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"date": day, "predictions": preds}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    return path


def load_history(history_dir="history"):
    out = []
    for path in sorted(Path(history_dir).glob("*.json")):
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return out


def _index(bars, date):
    for i, b in enumerate(bars):
        if b.date == date:
            return i
    return None


def _vol(bars, start, end):
    rets = [bars[i].close / bars[i - 1].close - 1 for i in range(start + 1, end + 1)]
    m = sum(rets) / len(rets)
    return math.sqrt(sum((r - m) ** 2 for r in rets) / len(rets))


def grade(history, bars_of):
    """{項目: [当たり数, 採点数]}。bars_of(symbol) は日足のリスト。"""
    tally = {}

    def add(key, hit):
        t = tally.setdefault(key, [0, 0])
        t[0] += bool(hit)
        t[1] += 1

    for day in history:
        for p in day.get("predictions", []):
            if "error" in p or "asOf" not in p:
                continue
            try:
                bars = bars_of(p["symbol"])
            except Exception:
                continue
            i = _index(bars, p["asOf"])
            if i is None:
                continue
            if i + 1 < len(bars):  # 翌営業日の上げ下げ
                add("翌営業日の上げ下げ", (p["probUp"] > 0.5) == (bars[i + 1].close > bars[i].close))
            m = p.get("morning")
            if m:
                j = _index(bars, m["baseClose"])
                if j is not None and j + 1 < len(bars):
                    add("日本株の今朝の予報", (m["probUp"] > 0.5) == (bars[j + 1].close > bars[j].close))
            o = p.get("outlook")
            if o:
                h = o.get("horizon", 20)
                if i + h < len(bars):
                    move = bars[i + h].close / bars[i].close - 1
                    if o.get("expectedMove"):
                        add("%d営業日の幅 (±1σ、3回に2回が目安)" % h, abs(move) <= o["expectedMove"])
                    if i >= h:
                        add("%d営業日は荒れるか" % h, (o["probBigger"] > 0.5) == (_vol(bars, i, i + h) > _vol(bars, i - h, i)))
                if o.get("expectedMove1w") and i + 5 < len(bars):
                    add("5営業日の幅 (±1σ、3回に2回が目安)", abs(bars[i + 5].close / bars[i].close - 1) <= o["expectedMove1w"])
    return tally
