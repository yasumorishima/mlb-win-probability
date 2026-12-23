# 球場のデータの作り方

`site/parks/<球場のid>.json`（42球場。idは MLB Stats API の venue id）を作るスクリプトです。サイトの表示には要りません。

```bash
pip install numpy scipy shapely          # drawings.js と outline.js は Playwright の Chromium を使います
mkdir work && cd work                    # 空のフォルダで（素材は約150MB、リポジトリには入れない）
export PYTHONPATH=../parks_build NODE_PATH=$(npm root -g)
python ../parks_build/fetch.py && node ../parks_build/drawings.js && node ../parks_build/outline.js
python ../parks_build/fit.py             # 球場の図を地図に重ねる（fit.json）
cp ../parks_build/by_hand.json home.json # 重ならなかった球場の位置（手で決めたもの）
python ../parks_build/build.py 3 17 22   # parks/<id>.json を書く
```

| 項目 | もと | 確かさ |
|---|---|---|
| フェンスの距離と高さ（1度ごと） | Baseball Savant の試合ページの表（37球場）。無い5球場は MLB Stats API の5か所の距離からなめらかにつなぎ、高さは公表値 | 測った値 |
| 以前の年の形（`old`） | Savant の年ごとの5か所の距離と、改修前の図（[GeomMLBStadiums](https://github.com/bdilday/GeomMLBStadiums)）。カムデン・ヤーズは公表された距離から | 5か所は測った値、間は推定 |
| ファウルゾーン、芝と土の境 | Baseball Savant の球場の図 | 図のとおり |
| まわりの建物・川・湾 | OpenStreetMap。高さの記録がない建物は、階数か種類からの推定 | 位置は測った値、高さは一部推定 |
| 客席・色・屋根・名物（`looks.py`） | 手で書いたもの | 似せて描いたもの。段数や色は実物と違うことがある |

`approx` が付いた球場は、地図との重ね方がおおよそです（屋根で隠れて図が重ならないため）。

地図のデータ: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)。`site/parks/*.json` の `b`（建物）、`w`（水）、`mast`（照明塔）は OpenStreetMap から作ったもので、[ODbL](https://opendatacommons.org/licenses/odbl/) のもとで使えます。球場の測定値の権利は MLB Advanced Media, L.P. にあります。
