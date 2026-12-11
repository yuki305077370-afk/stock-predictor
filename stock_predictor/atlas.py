"""ATLAS の株価ウォッチ (C:\\Users\\<you>\\株価) との連携。

- brief.py の WATCHLIST / NEWS_QUERY をそのまま監視銘柄として使う
  (brief.py は実行せず、ソースから値だけ読む)。
- brief.py data が作る data.json のニュース見出しを使い回す。
- 予測結果を predictions.json としてそのフォルダに書き出す。
"""
import ast
import datetime
import json
from pathlib import Path


def _literal(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    return None


def load_watchlist(atlas_dir):
    """[(symbol, 日本語名)] と {symbol: ニュース検索語} を返す。"""
    source = (Path(atlas_dir) / "brief.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    watchlist = [tuple(item) for item in (_literal(tree, "WATCHLIST") or [])]
    if not watchlist:
        raise ValueError("brief.py に WATCHLIST が見つかりません")
    return watchlist, dict(_literal(tree, "NEWS_QUERY") or {})


def load_news(atlas_dir):
    """data.json に入っている銘柄ごとのニュース見出し {symbol: [ {title, url, ...} ]}。"""
    try:
        data = json.loads((Path(atlas_dir) / "data.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {s["symbol"]: s.get("news", []) for s in data.get("stocks", []) if "symbol" in s}


def load_next_earnings(atlas_dir):
    """data.json にある次の決算日 {symbol: "YYYY-MM-DD"} (Yahoo の nextEarnings)。"""
    try:
        data = json.loads((Path(atlas_dir) / "data.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for s in data.get("stocks", []):
        ts = (s.get("metrics") or {}).get("nextEarnings")
        if "symbol" in s and ts:
            out[s["symbol"]] = datetime.date.fromtimestamp(ts).isoformat()
    return out


def write_predictions(atlas_dir, predictions):
    path = Path(atlas_dir) / "predictions.json"
    payload = {"date": datetime.date.today().isoformat(),
               "updated": datetime.datetime.now().strftime("%m/%d %H:%M"),
               "note": "過去の値動きから機械的に出した参考値です。投資判断はご自身で行ってください。",
               "predictions": predictions}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
