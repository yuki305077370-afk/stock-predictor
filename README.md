# stock-predictor

株価とニュースを集めて、翌営業日に終値が上がるか下がるかを予測し、その予測が過去にどれだけ当たったかをバックテストで確かめるツールです。

ATLAS の株価ウォッチ (`C:\Users\<you>\株価` の `brief.py` / `server.py`) と同じ Yahoo Finance のデータを使い、監視銘柄 (`WATCHLIST`) とニュース (`data.json`) をそのまま読み込めます。Python 3.10 以上の標準ライブラリだけで動くので、追加のインストールは要りません。

> 過去の値動きから機械的に出した参考値です。将来の値動きを保証するものではなく、投資判断はご自身で行ってください。

## 使い方

```bat
cd stock-predictor

rem ATLAS の監視銘柄をまとめて予測し、株価フォルダに predictions.json を保存
python -m stock_predictor watchlist --atlas C:\Users\<you>\株価 --write

rem 好きな銘柄を予測 (ニュースの強気・弱気も表示)
python -m stock_predictor predict NVDA 4661.T --news

rem 3つのモデルの成績を比べる (5年分、手数料 10bp)
python -m stock_predictor backtest NVDA --period 5y

rem 日足を CSV に保存 (オフラインで試すときは --csv で読み込める)
python -m stock_predictor fetch NVDA --out data\NVDA.csv
```

`backtest` は銘柄ごとにモデルの的中率・基準・リターン・最大ドローダウン・Sharpe 比・売買回数を一覧にします。

**基準** は「毎日同じ答え (多かった方) を言い続けた場合の的中率」です。モデルの的中率がこれを超えなければ、予測には意味がありません。

## 仕組み

| ファイル | 役割 |
| --- | --- |
| `data.py` | Yahoo Finance のチャート API から日足を取得 (分割・配当調整済み、取引中の未確定の当日分は除く)。CSV への保存とその日のキャッシュ |
| `news.py` | Google ニュース RSS の見出し取得と、単語数による強気・弱気スコア (-1〜+1) |
| `features.py` | 1日・5日・20日リターン、移動平均乖離、RSI、ボラティリティ、出来高比 |
| `models.py` | `sma` (5日線と25日線のクロス)、`momentum` (10日前より高いか)、`logistic` (上の特徴量のロジスティック回帰) |
| `backtest.py` | ウォークフォワード検証。各日の終値時点までのデータだけで学習・予測し、翌日の値動きで答え合わせ |
| `atlas.py` | ATLAS の `brief.py` から WATCHLIST を読み (実行はしない)、`data.json` のニュースを使い、`predictions.json` を書く |

バックテストのルール: 上がる確率が 50% を超えた日は終値で買って翌日の終値まで持ち、それ以外は持ちません (`--short` で空売り)。ポジションが変わるたびに手数料 (`--cost`, 既定 10bp) を引きます。ロジスティック回帰は直近 500 日で学習し、20 営業日ごとに学習し直します。

`watchlist` は ATLAS の `data.json` にある見出し (Yahoo Finance、主に英語) を、`predict --news` は Google ニュースの日本語見出しを使うので、同じ銘柄でもスコアは違うことがあります。ニュースのスコアは表示するだけで、予測には使っていません。過去のニュースをさかのぼって集められず、バックテストで効果を確かめられないためです。

## テスト

```bat
python -m unittest discover -v
```

ネットワークを使わず、作った値動き (トレンド、ランダムウォーク、翌日方向に信号を仕込んだ系列) とサンプル応答で確かめます。主に次の点を見ています。

- 未来のデータを使っていないこと (先の日足を変えても、その日の特徴量・学習結果が変わらない)
- 信号がある系列ではロジスティック回帰が 70% 以上当て、ランダムウォークでは 50% 前後になること
- 手数料・空売り・最大ドローダウンの計算
- ATLAS の `brief.py` を実行せずに WATCHLIST を読めること
