---
name: manga-layer-dataset
description: 漫画コマを4レイヤー(吹き出し・前景・人物・背景)に分けた、初期の版のシーンと素材を、ComfyUIのMing-Image-0.2-DesignとPython合成で作る。シーン・絵柄・群衆の追加、シーン素材の作り直しを頼まれたときに使う。コマのデータセットの作成・増量・ラベル・公開は manga-panel-labels を使う。
---

# 漫画レイヤー分解データセットの生成

**コマのデータセット(ラベル・Parquet・Hugging Face公開)を作る・増やす・直すときは、スキル `manga-panel-labels` を使う。** こちらは、初期の4レイヤー版のシーンと素材を作る手順。

プロジェクトは `このリポジトリのフォルダ`。合格基準と書き方をまとめた `quality.md`(このフォルダ)を読んでから始める。

## レイヤーの定義
| レイヤー | 入れるもの | 形式 |
|---|---|---|
| SPEECH_BALLOONS | 吹き出し、ナレーション枠、擬音。吹き出しの中は下地色で塗りつぶす | 透過RGBA |
| FOREGROUND | 人物の手前にあり、人物の体の一部を隠している物 | 透過RGBA |
| CHARACTERS | 主要人物と、持ち物・乗り物。隠れた部分も含めた全身の絵 | 透過RGBA |
| BACKGROUND | 場所、空間に置かれた物、顔のない群衆 | 不透明RGB |

- INPUTは台詞の文字入り。文字だけの画像は `balloon_text.png` に分ける。
- 4レイヤーを毎回出力し、使わないレイヤーは全面透明にする。
- カテゴリ: 01全部 / 02背景 / 03背景+人物 / 04背景+吹き出し / 06背景+人物+吹き出し / 07背景+人物+前景。

## 準備
モデルのダウンロード先と置き場所は `README.md` にある。ComfyUIが `config.json` の `comfyui_url` で動いていることを `/system_stats` で確かめる。以下はbashで実行する。
```bash
cd <このリポジトリ> && export PYTHONUTF8=1 && PY=.venv/bin/python   # numpy, pillow, scipy
```
1枚約12.5秒(RTX 5090、約4MP)、1シーン4枚。長い処理はバックグラウンドで実行し、ログを `output/logs/` に残す。

## 手順

### 1. シーンを足す
`scenes/catalog.txt` の末尾に `@絵柄ID` の行と、1シーン1行を書く。

`id|題名|g(白黒)/c(カラー)|比率|full/upper/wide|カメラ|背景|人物|前景|擬音|台詞`

- 画像の説明は英語、擬音と台詞は日本語。台詞は `/` 区切り。接頭辞は `n:` ナレーション、`s:` 叫び、`h:` 横書き。
- IDは `g s n j d k` + 2桁。101件目以降や新しい頭文字を使うときは、`preview.py` の正規表現と `gen_catalog.py` の並べ替えを広げる。
- シーンは1つずつ別の場所・状況・職業・時代にする。カラー約20%、群衆15〜20%、絵柄の件数は均等。
- 絵柄を足すときは `scenes/styles.json`、`gen_catalog.py` の `LINE`・`BG`、`make_balloons.py` の `ST` に書く。

### 2. 素材を作る
```bash
$PY gen_catalog.py --check                    # 書式と件数の確認
$PY gen_catalog.py > output/logs/gen.log 2>&1 # 残りの素材を生成(再開可)
$PY make_balloons.py                          # 吹き出し(本体と文字を分離)
$PY gen_crowds.py                             # 群衆。種類は T と ST に書く
```
吹き出しの形を増やす: `draw_balloon_shapes_rough.py`(ギザギザ、ウニ、思考、想像)、`draw_balloon_shapes.py`(連結、チャット、語り枠)、`draw_hboxes.py`(横長の□枠)。

### 3. 素材を目視で仕上げる
1. `$PY preview.py assets characters`(`foreground` `background` `speech_balloons` `crowds` も)で全素材を見て、`quality.md` の合格基準と照らす。`$PY qc_fix.py list` で検査結果も見る。
2. 合格: 端が切れた素材も、切れた側をコマの外へ出せるなら使う。`$PY qc_fix.py pass <素材ID> --why 理由`
3. 擬音の記録を絵の字に揃える: `$PY qc_fix.py text <素材ID> <絵の字>`
4. 作り直し: 説明文を `quality.md` の書き方に整え、新しいseedで作る。`$PY gen_catalog.py --ids k02_characters --seed-base 7000 --force`
5. 群衆の輪郭を整える: `$PY qc_fix.py halo <群衆ID>`
6. `$PY qc_fix.py sheet <ID...>` で並べて見直し、全素材が合格するまで続ける。

### 4. 口の位置を記録し、配置を作る
`scenes/mouths.txt` に `ID 口x 口y 頭半径` を書く(素材画像内の比率。半径は幅に対する比)。一覧画像の目盛りで読み、人物を作り直すたびに測る。2人いる場合は続けて書き、台詞の話者は手前の大きい1人にする。
```bash
$PY auto_layout.py d01 g12                            # scenes/comp2_<ID>.json を作る(ID省略で全部)
$PY auto_layout.py --salt 1 --out scenes/salt1        # 同じ素材で別配置を作る
$PY compose_v2.py scenes/comp2_*.json --check output/tests/layout_check   # INPUTを縮小で確認
$PY contact.py output/tests/layout_check              # 一覧 output/previews/contact_N.png
```
`auto_layout.py` の調整表: `COVER`(前景が隠す割合)、`DARK`(黒地の吹き出し)、`THINK`(思考にする台詞の番号)、`CROWD`(群衆)、`BREAKS`(改行位置)、`FEET`/`TOP`(素材の下端・上端をコマの外へ出す)。1件だけの調整はJSONを直接編集する。
全シーンに「前景が人物の何%を隠す」と表示され、一覧を全部見て合格にしてから次へ進む。

### 5. 合成して仕上げる
空の `output/dataset` に対して、定義1つにつき1回実行する。
```bash
ls scenes/comp2_*.json | xargs -P 4 -n 5 sh -c '.venv/Scripts/python compose_v2.py "$@" >> output/logs/compose_$$.log 2>&1' _
```
1シーン最大12サンプル、約130MB、1並列で約45秒。ログの全行が `OK` で、`$PY preview.py samples output/dataset <ID>` の代表画像が合格基準を満たせば完成。
新しく分かった良い書き方は `quality.md` に足し、スクリプトを揃える。

### 検証用(val)データを作る
1. 学習用と別の場所・職業・小物でシーンを書き、IDを `scenes/val_ids.txt` に1行ずつ足す。群衆は検証専用の種類を割り当てる。
2. 素材作りと目視は手順2〜4と同じ。配置は `$PY auto_layout.py --split val`(保存先 `scenes/val/`。隣のコマも検証用どうしで組まれる)。
3. 合成は `--dataset output/dataset_val` を付ける。
4. 両データの `metadata.json` にある `assets`・`neighbor_assets`・`crowd` を比べ、共通素材が0件であることを確かめて完成。

## 学習に使う比率(提案)
エポックごとに各シーンから1パターンを抽選する。01 35 / 06 25 / 07 15 / 03 9 / 02 8 / 04 8(%)。はみ出しは約25%。検証用シーンは全パターンを検証専用にする。抽選リスト、書き出し形式は、学習モデルが決まった時点で作る。
