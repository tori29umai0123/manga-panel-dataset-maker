---
name: manga-panel-labels
description: 漫画コマの「レイヤー分解」と「bbox・領域ラベル検出」の両方を学習できるデータセットを作る。1人1枚の素材を組み替えて2,000枚規模のコマを合成し、台詞の文字・吹き出し(しっぽ込み)・手書き文字・漫符・人物(1人ずつ)・前景(どの人物を隠すか)・コマ内側・群衆のラベルを書き出す。「コマのデータセットを2000枚作って」「bboxラベルのデータ」「枚数を増やして」「ラベルを書き出して」と頼まれたときに使う。素材の生成そのものは manga-layer-dataset を使う。
---

# 漫画コマの レイヤー+ラベル データセット

プロジェクトは `このリポジトリのフォルダ`。1サンプルに、レイヤー画像とラベルの両方が入る。流れは「素材をそろえる → 定義を作る → 合成する → ラベルを書き出す → 見て合格にする」。

## 1サンプルの中身 `output/panels/<train|val>/samples/000001/`
| ファイル | 内容 | 使う学習 |
|---|---|---|
| `input.png` | 文字入りの完成コマ(まわりに余白と隣のコマが少し入る) | 両方の入力 |
| `character_1.png`… | 人物1人ずつの透過レイヤー。隠れた部分も描かれている | レイヤー |
| `characters.png` | 全員をまとめた透過レイヤー | レイヤー |
| `foreground_1.png`… `foreground.png` | 前景1つずつと、まとめ | レイヤー |
| `speech_balloons.png` | 吹き出し。中の文字は下地色 | レイヤー |
| `handwriting_1.png`… | 手書き文字1つずつ | 両方 |
| `symbol_1.png`… | 漫符1つずつ | 両方 |
| `balloon_text.png` | 台詞の文字だけ | 両方 |
| `background.png` | 不透明の背景。群衆を含む | レイヤー |
| `label.json` | 領域・bbox・関係 | bbox |

使わないレイヤーは全面透明の画像になる。

## ラベルの定義
| 種類 | 範囲 | 付く情報 |
|---|---|---|
| `text` | 台詞の文字 | 文字列、縦横、どの吹き出しか |
| `balloon` | 吹き出しとナレーション枠。しっぽと、雲形から続く丸の列も含む | 形、しっぽの種類、話者 |
| `handwriting` | 手書き文字。擬音・声・手描きの台詞を1種類にまとめる | 文字列、`mirrored`(左右反転)、`upside_down`(上下反転)、加工の内容 |
| `symbol` | 漫符(汗・怒り・ハート・音符など) | `meaning`: 意味、`belongs_to`: 付いている人物、反転、加工の内容 |
| `character` | 人物1人(持ち物・乗り物込み)。`p1` `p2`… | 見えている割合、全身のbbox |
| `foreground` | 人物を隠している手前の物 | `occludes`: 隠している人物の一覧 |
| `panel` | 枠線の内側 | 四隅の座標 |
| `crowd` | 顔のない群衆を1つにまとめたもの | `iscrowd` |

- `bbox` は見えている範囲、`bbox_full` は隠れた部分も含めた範囲。形式は `[x, y, 幅, 高さ]`。
- `relations`: `occludes`(前景→人物、人物→人物。割合つき)と `speaks`(人物→吹き出し)。

## 手順
bashで実行する。長い処理はバックグラウンドで行い、ログを `output/logs/` に残す。
```bash
cd <このリポジトリ> && export PYTHONUTF8=1 && PY=.venv/bin/python   # numpy pillow scipy pycocotools
```

### 1. 素材をそろえる
```bash
$PY remix.py --stock --n 2000            # 絵柄・色ごとの在庫と、平均使用回数
$PY remix.py --stock --n 200 --split val
```
2,000枚での目安は、平均使用回数が人物10回以下、背景・前景12回以下。絵柄と色の組ごとに人物6人以上。
増やすときはスキル `manga-layer-dataset` の手順1〜3で素材を作り、目視で合格にする。人物は1人1枚で作る。
- `scenes/catalog.txt` の人物欄は、左から `1人目の説明 ;; 2人目の説明`。`{0.8}` を前に付けると背の高さの比になる。
- 説明には、年齢と性別、髪、上から下までの服と靴、持ち物、動作を書く。カラーは色と `every part painted in color` も書く。
- 素材の一覧: `$PY sheets.py <IDを1行ずつ書いたファイル> characters` → `output/previews/rev_characters_N.png`
- 人物の口の位置を `scenes/mouths.txt` に書く。1人のシーンは `g21 x y 頭半径`、複数人は `g25_1 x y 頭半径`。記録した人物から組み替えの対象になる。
- 台詞は `scenes/lines.txt` に足す。`/` が改行。接頭辞は `n:` ナレーション、`s:` 叫び、`t:` 思考の雲、`h:` 横書き。

#### 手書き文字と漫符
素材はMOSS Imageに文章の指定だけで描かせた `output/assets/handwriting_own/OWH0001` と `symbols_own/OWS0001`(シード違いは `OWS0001_2`)。1点につき、黒い線だけの透過PNG、線のマスク `_line.png`、塗ってよい内側のマスク `_fill.png`、情報の `.json` がある。
```bash
$PY gen_marks.py --hand 400 --sym 200 --seeds 3   # 生成。途中から再開できる。数を増やすと後ろに足される
$PY gen_marks.py --sheet                           # 一覧: output/previews/own_hand_N.png, own_sym_N.png
$PY variation.py                                   # 加工の見本: output/previews/variation_handwriting.png, variation_symbol.png
```
一覧を目で見て、使うものは `.json` の `pass` を `true` にする。手書き文字は、実際に描かれている文字を `drawn` に書く。これがラベルの文字列になる。
`variation.py` が、使うたびに傾き・伸縮・歪み・反転・線の太さ・描き方・白フチ・色を変える。反転の割合は `MIRROR` と `UPSIDE`、意味ごとの色は `HUE`。漫符の種類を足すときは `gen_marks.py` の `SYM` に意味・付ける場所・形の説明を1行加える。

#### 人物を大量に足す
```bash
$PY gen_people.py --list --n 1000   # 年齢・性別・絵柄・服・表情・ポーズの割合どおりの名簿 scenes/people.jsonl
$PY gen_people.py                   # 生成。途中から再開できる
$PY gen_people.py --sheet           # 一覧: output/previews/people_N.png
$PY find_mouths.py                  # 口の位置と頭の大きさを測る。測った人物から組み替えの対象になる
```
番号が10の倍数の人物は val に入る。

#### 背景と前景を大量に足す
`scenes/places.txt` に場所(`i|` 屋内、`o|` 屋外)、`scenes/objects.txt` に物を、英語で1行ずつ書く。1行から絵柄を変えて2枚できる。
```bash
$PY gen_places.py            # 生成。途中から再開できる
$PY gen_places.py --sheet    # 一覧: output/previews/places_background_N.png, places_foreground_N.png
```
行番号が10の倍数の行は val に入る。場所は誰もいない風景として、物は単体で手前に置ける大きさの物として書く。
一覧を全部見て、次の姿のものを使う。
- 背景: 場所だけが四辺まで描かれ、人も顔もない。店や施設は架空のものに見える。カラーは全体に色がある。
- 前景: 物だけが輪郭どおりに切り抜かれ、一目で何か分かる。形と模様は一般的なもの。
使わないものは `output/assets/manifests/<ID>.json` の `qc.pass` を `false` にし、`qc.why` に理由を書く。以後の生成と合成はこの印に従う。人物も同じ方法で選ぶ。

#### 配置の決まり
`auto_layout.py` が次の順に置く。人物 → 前景 → 群衆 → 吹き出し → 漫符 → 手書き文字。
- しっぽは、話者へ向かう道が空いているときに付く。`speaks` の関係は、しっぽの先にいる人物と一致する。
- 漫符は、意味に合う場所(頭の横・上・額・頬・口元・両脇)へ、空いている人物から順に置く。

### 2. 24枚で試す
```bash
$PY remix.py --n 24 --out output/tests/remix
$PY compose_set.py "output/tests/remix/defs/*.json" --out output/tests/remix
$PY export_labels.py output/tests/remix && $PY export_labels.py output/tests/remix --view 24   # output/previews/labels_N.png
```
`labels_N.png` を見て、下の合格基準を満たしたら本番へ進む。

### 3. 本番を作る
```bash
for i in 0 1 2 3 4 5; do $PY remix.py --n 2000 --split train --part $i/6 > output/logs/remix_train_$i.log 2>&1 & done; wait
$PY remix.py --n 200 --split val > output/logs/remix_val.log 2>&1
for s in train val; do for i in 0 1 2 3; do $PY compose_set.py "output/panels/$s/defs/*.json" --out output/panels/$s --part $i/4 > output/logs/set_${s}_$i.log 2>&1 & done; wait; done
```
1枚約11MB、1並列で約9秒。どちらの処理も、同じコマンドをもう一度実行すると続きから進む。枚数を増やすときは `--n` を大きくして同じコマンドを実行し、新しい組み合わせは `--seed` と `--out` を変えて作る。

### 4. ラベルを書き出して検証する
```bash
$PY export_labels.py output/panels/train && $PY export_labels.py output/panels/val
$PY export_labels.py output/panels/train --view 48
```
| 出力 | 用途 |
|---|---|
| `coco.json` | 領域とbbox(COCO形式)。`images[].relations` に関係 |
| `yolo/*.txt` | bboxだけの検出器 |
| `layers.jsonl` | レイヤー分解用の一覧。1行1サンプル |

## 合格基準
- サンプル数が予定どおりで、`検査合格` がサンプル数と同じ。`領域とbboxの不一致` と `学習と検証の共通素材` が0。
- 人数の割合が下の表どおり。
- 確認画像で、人物の枠が1人に1つずつ付き、全員の顔が見える。前景は人物の体に重なり、`f1>p2` の相手が絵と合う。吹き出しの枠がしっぽの先まで届き、しっぽが話者へ向く。コマの枠が枠線の内側に沿う。
- `compose_set.py` のログの全行が `OK`。`FAILED` の番号は定義を `defs/` から外し、手順3を実行して埋める。

## 割合の設定(`remix.py` の先頭)
| 表 | 値 |
|---|---|
| `PEOPLE` 人数 | 0人8% 1人42% 2人24% 3人12% 4人7% 5人4% 6人3% |
| `FG` 前景の数 | 0個25% 1個50% 2個20% 3個5% |
| `HAND` 手書き文字の数 | 0個35% 1個45% 2個15% 3個5% |
| `SYMBOL` 漫符の数 | 0個45% 1個35% 2個15% 3個5% |
| `LINES` 台詞の数 | 0〜4個 |
| `KIND` 台詞の種類 | 普通50% 思考の雲15% 叫び12% ナレーション10% ほか |
| `COLOR` `CROWD_RATE` `BREAKOUT` | 20% 15% 25% |

7人目以降と顔のない人々は `crowd` にまとめる。実際の漫画で試して弱かった種類は、その割合を上げて作り足す。

## 学習での使い方
- レイヤー分解: `layers.jsonl` を読み、`input.png` から各レイヤーを予測する。
- 検出・領域分割: `coco.json` を読む。前景と人物の組は `relations` を教師にする。
- 最終評価は、手でラベルを付けた実際の漫画のコマで行う。ラベルの定義はこの表に合わせる。
