---
license: cc0-1.0
language:
- ja
pretty_name: manga-panel-dataset
task_categories:
- object-detection
- image-segmentation
tags:
- manga
- comic
- layer-decomposition
- synthetic
size_categories:
- {size}
configs:
- config_name: canvas
  default: true
  data_files:
{splits}
- config_name: preview
  data_files:
  - split: train
    path: preview/*
---

# manga-panel-dataset

漫画のコマの**レイヤー分解**と**領域・bbox検出**に使える、合成の学習データです。
人物・背景・前景・手書き文字・漫符を画像生成モデルに描かせ、プログラムで組み合わせています。重なって隠れた部分も描かれた透過レイヤーと、画素単位で合ったラベルが付きます。

作成プログラム: [manga-panel-dataset-maker](https://github.com/tori29umai0123/manga-panel-dataset-maker)

## 中身

| 場所 | 内容 |
|---|---|
| `canvas/` | **キャンバス配置済みデータ**。{counts}。完成画像と同じ大きさの画像に、素材を1つずつ置いたもの |
| `preview/` | 完成したコマの縮小画像{n_preview}枚 |
| `manga-panel-samples.tar` | {n_tar}コマをPNGのまま入れたもの。レイヤーを種類ごとにまとめた画像、`coco.json`、`yolo/` も入っています |
| `coco_samples.json` | tarに入っているコマのラベル(COCO形式) |

## 使い方
```python
from datasets import load_dataset
ds = load_dataset("{repo}", "canvas", split="train")
x = ds[0]
x["image"]         # 完成したコマ
x["image_clean"]   # 紙の色やインクのにじみを加える前の絵。加えていないコマでは None
x["layers"]        # 素材1つにつき1枚。奥から手前の順
x["layer_names"]   # ["background", "character_1", "foreground_1", "balloon_1", "text_1", ...]
x["objects"]       # bbox [x, y, 幅, 高さ]、category、layer、text、font、font_size、handwriting_text
x["panel_bbox"]    # コマ全体を囲む長方形 [x, y, 幅, 高さ]
x["panel_mask"]    # コマの内側。白が内側。斜めの枠や波線の枠でも、実際の形のとおり
x["panel_shape"]   # コマの形の名前
x["label"]         # 領域、重なり、話者なども入ったJSON文字列
```

| レイヤー名 | 内容 |
|---|---|
| `background` | 背景(顔のない群衆、足元の影、人物のまわりの白フチを含む)。不透明 |
| `character_N` | 人物1人。ほかの物に隠れた部分も描かれています |
| `foreground_N` | 人物を隠す手前の物 |
| `handwriting_N`、`symbol_N` | 手書き文字、漫符。重なりは手前から、手書き文字と漫符(同格)、活字、吹き出し、前景、人物(持ち物や乗り物を含む)、背景の順です |
| `balloon_N` | 吹き出し。中の文字は抜いてあります |
| `text_N` | 活字の文字。吹き出しの中の台詞と、枠も吹き出しもない活字の2通りがあります |

- どのコマにも、人物・前景・吹き出し・活字・手書き文字・漫符が1つ以上あります。
- `background` 以外は透過画像です。キャンバスからはみ出た部分は、端で切れています。
- レイヤーはコマ枠で切り抜く前の絵です。完成画像にはコマ枠があり、周りに隣のコマや余白も写っています。コマの内側は `panel_mask` で分かります。
- コマ枠に掛かる手書き文字は、枠で切らず、枠線の上から外へはみ出しています。
- 紙の色やインクのにじみを加えたコマが約3割あります。レイヤーを重ねた結果と画素単位で一致するのは、`image_clean`(ないコマでは `image`)です。位置はどちらも同じです。
- `objects` の `bbox` は、完成画像で見えている範囲です。隠れた部分も含む範囲は、`label` の `bbox_full` にあります。

### 文字のラベル
- `text`: 活字の内容。`font`: 書体の種類。`font_size`: 文字の大きさ。`handwriting_text`: 手書き文字の内容。当てはまらない行は空文字、`font_size` では0です。
- `font_size` は、`image` の中での1文字の大きさ(全角1文字分の幅と高さ。単位はピクセル)です。画像を縮めて使うときは、同じ倍率を掛けてください。
- 活字の文章は、全体で一度も重複しません。
- 手書き文字の約2割は余白に書いた細いマーカーの文字、約1割は吹き出しの端に白フチ付きで重ねたひとことです。
- 手書き文字は、1か所につき1枚ずつ描き、**画像を見て読み取った文字**を記録しています。
- 同じ番号の `text_N` と `balloon_N` が、台詞と吹き出しの組です。枠も吹き出しもない活字には、対応する `balloon_N` がありません({n_plain}コマ)。

### `label` に入っているもの
| 項目 | 内容 |
|---|---|
| `order`、`voice` | 読む順番、声の種類(普通、叫び、思考、ナレーションなど) |
| `emphasis`、`emphasis_font_size` | 強調した言葉と、その部分の文字の大きさ |
| `ruby` | ふりがなの一覧。`{"base": "地図", "ruby": "ちず", "start": 0, "end": 2, "bbox": [x, y, 幅, 高さ], "font_size": 34.5}` の並び。`start` と `end` は本文 `text` の中の位置(0から数え、`end` は含まない)、`bbox` と `font_size` はふりがなの範囲と文字の大きさ。`text` にはふりがなを含まない |
| `speaker`、`tail` | 吹き出しの話者、しっぽの種類と先端の位置 |
| `group`、`breakout` | 連結した吹き出しの組、コマ枠からはみ出しているか(吹き出し、手書き文字、人物、前景) |
| `behind` | 手書き文字が人物の後ろにあるか。今はすべて手前(`false`) |
| `style` | 手書き文字の描き方。`lettering`=擬音や叫びなどの書き文字、`marker`=細いマーカーの書き込み |
| `on_balloon` | 台詞に添えて吹き出しに重ねた書き込みの、重なっている吹き出しの `name` |
| `face_covered_by` | 顔の2割以上に重なっている吹き出しと、隠れた割合 |
| `notches` | 吹き出しの内側への切り込みの、先の座標 |
| `face_visible`、`shot` | 顔が見えるか、構図の種類(`normal` はふつうの構図。`touch` は相手の肩・胸元・顔に手が届く構図、`over` は肩越し、`near` は手前と奥、`facing` は向かい合う、`backs` は背中合わせ) |
| `relations` | 隠している・話している・漫符が付いている、の関係 |
| `background`、`frame`、`tone`、`print` | 背景の種類、枠線、網点トーン、印刷の質感 |

## 作り方
- 人物・背景・前景・群衆・演出背景の一部: [Ming-Image 0.2 Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design)
- 手書き文字・漫符・柄背景のモチーフ: [MOSS Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)
- 集中線や網点などの演出背景、吹き出し、活字、配置、仕上げ: プログラム

素材は文章の指定だけで生成し、一覧を目で見て選びました。

吹き出しの端に重ねるひとことの向きと位置の割合は、[Manga109-s](https://huggingface.co/datasets/hal-utokyo/Manga109-s) を計測した結果を参考にしました。Manga109-sの画像は含みません。

## 知っておいてほしいこと
- 画像はすべてAIとプログラムによる生成物です。実在の人物や場所を描いたものではありません。
- 背景の看板などには、意味の通らない文字が含まれます。背景の文字にはラベルが付きません。
- 台詞・人物・背景の組み合わせはランダムです。場面の意味は通っていません。
- 実在の作品や商品に似て見えるものは見つけた範囲で外しています。お気づきのものがあれば、Communityタブで教えてください。

## ライセンス
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.ja)。表示なしで、商用も含めて自由に使えます。
