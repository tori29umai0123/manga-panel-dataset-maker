# manga-panel-dataset-maker

データセット [manga-panel-dataset](https://huggingface.co/datasets/tori29umai/manga-panel-dataset) を作るプログラムです。完成したデータをすぐ学習に使いたい場合は、リンク先のデータだけで足ります。

漫画のコマを合成し、**レイヤー分解**と**領域・bbox検出**の両方に使える学習データを作ります。
素材(人物・背景・前景・手書き文字・漫符)は文章の指定だけで画像生成モデルに描かせ、Pythonで組み合わせます。1コマごとに、完成画像、透過レイヤー、ラベル、重なりと話者の関係が出力されます。

![合成したコマ](docs/sample.jpg)

ラベルを重ねた確認画像: [docs/labels.jpg](docs/labels.jpg)

## 必要なもの
- Python 3.11以上。合成とラベルの書き出しはCPUだけで動きます
- 素材を作るには [ComfyUI](https://github.com/comfyanonymous/ComfyUI) の新しい版とNVIDIAのGPUが必要です。標準のノードだけを使います

動作を確認した環境は Windows 11、Python 3.13、ComfyUI 0.48.0、RTX 5090 です。下のコマンドはLinux(DGX Sparkを含む)向けに書いています。Windowsでは Git Bash を使い、`.venv/bin/python` を `.venv/Scripts/python` に読み替えます。

## 1. 準備
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PYTHONUTF8=1 PY=.venv/bin/python
cp config.example.json config.json            # ComfyUIのアドレスを書く
$PY check_setup.py                           # 最初は「素材」がNG。手順2で作るとOKになる
```
コマンドはすべて、このフォルダで実行します。

### 追加フォント（任意）

同梱の Noto Sans JP と Noto Serif JP だけでも生成できます。
書体を増やす場合は、下の配布元からダウンロードし、ZIP は展開して指定の TTF を
`fonts/` 直下に置いてください。OS へのインストールは不要です。
追加フォントはリポジトリに含めていません。利用条件は各配布元で確認してください。

| 設定値 | ダウンロード | ファイル名 |
|---|---|---|
| mincho | [源暎アンチック v5.1（ZIP）](https://okoneya.jp/font/GenEiAntique_v5.1.zip) | `GenEiAntiqueNv5-M.ttf` |
| gothic | [源暎エムゴシック v2.0（ZIP）](https://okoneya.jp/font/GenEiMGothic_v2.0.zip) | `GenEiMGothic2-Black.ttf` |
| rounded | [M PLUS Rounded 1c（TTF）](https://raw.githubusercontent.com/google/fonts/main/ofl/mplusrounded1c/MPLUSRounded1c-Regular.ttf) | `MPLUSRounded1c-Regular.ttf` |
| pop | [源暎ぽっぷる v1.0（ZIP）](https://okoneya.jp/font/GenEiPOPle_v1.0.zip) | `GenEiPOPle-Bk.ttf` |
| other | [源暎エムゴシック v2.0（ZIP）](https://okoneya.jp/font/GenEiMGothic_v2.0.zip) | `GenEiMGothic2-Regular.ttf` |

配置の作成時と枠のない活字の追加時に、テキストごとにランダムに書体を選びます。
候補は配置済みの追加書体と、従来の絵柄別設定（`noto`）で、選択確率は均等です。
選択結果は配置定義の `speech[].font` と text ラベルの `font` に保存します。
再合成には記録された書体が必要です。`font` のない既存の定義には、`texts.py` が書体を割り当てます。

### モデル
| 用途 | 配布元 | ファイル | `ComfyUI/models/` の中の置き場所 |
|---|---|---|---|
| 人物・背景・前景 | [Comfy-Org/Ming-Image](https://huggingface.co/Comfy-Org/Ming-Image) | `ming_image_0.2_design_int8_convrot.safetensors` | `diffusion_models/` |
| | | `ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors` | `text_encoders/` |
| | | `ming_image_vae_bf16.safetensors` | `vae/` |
| 手書き文字・漫符 | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) | `moss_image_sft_int8_convrot.safetensors` | `diffusion_models/` |
| | | `qwen3.5_9b_w4a8_gptq.safetensors` | `text_encoders/` |
| | | `flux2-vae_small.safetensors` | `vae/` |

別の精度のファイルを使うときは、`config.json` のファイル名を書き換えます。MOSS Imageには `bf16` 版もあります。
`config.json` の `attention` は空なら標準の方式です。`comfy kitchen attention` が使える環境では、その名前を書くと素材を作ったときと同じ設定になります。

```bash
$PY check_setup.py --generate                 # 4種類を1枚ずつ生成 -> output/tests/setup/
```

## 2. 素材を作る
```bash
# 吹き出しの形(CPUだけ)
$PY draw_balloon_shapes.py && $PY draw_balloon_shapes_rough.py && $PY make_balloons.py
# シーン(背景・人物・前景・擬音の組)と群衆
$PY gen_catalog.py && $PY gen_crowds.py
# 1人ずつの人物、背景と前景、手書き文字と漫符
$PY gen_people.py && $PY gen_people.py --sheet
$PY gen_places.py && $PY gen_places.py --sheet
# 寄りや角度を変えた人物(どアップ、後ろ姿、手だけ、足元だけ、見下ろし、見上げ)
$PY gen_shots.py && $PY gen_shots.py --sheet
$PY gen_marks.py --hand 400 --sym 200 --seeds 3 && $PY gen_marks.py --sheet
```
途中で止めても、同じコマンドで続きから進みます。少しだけ試すときは、`gen_people.py` と `gen_places.py` に `--first 48` を付けます。

できた素材は `output/previews/` の一覧を見て、使うものを選びます。選び方は `skills/manga-panel-labels/SKILL.md` にあります。手書き文字と漫符は、`.json` の `pass` を `true` にしたものが使われます。

吹き出しのしっぽは、人物の頭のあたりのランダムな位置へ向けます。頭の位置は、輪郭から出した目安です。`scenes/mouths_auto.json` は配布中の素材の記録なので、素材を自分で作ったときは空にします。
```bash
echo '{}' > scenes/mouths_auto.json
$PY remix.py --stock --n 2000                # 素材の在庫と、平均使用回数
```

## 3. コマを作る
まず24枚で確かめます。
```bash
O=output/panels/test24
$PY remix.py --n 24 --seed 91 --out $O
$PY compose_set.py "$O/defs/*.json" --out $O
$PY export_labels.py $O && $PY export_labels.py $O --view 24     # output/previews/labels_N.png
```
本番を作る(約22GB)。配置を決めたあと、コマごとに専用の手書き文字と背景を描きます。
```bash
mkdir -p output/logs; O=output/panels/train
bash plan.sh 2000 6                                             # 配置。12%は人物どうしが絡むコマ。作成済みの番号は変えずに、2000コマになるまで足す
# 演出背景
$PY gen_effects.py $O && $PY gen_effects.py $O --sheet
# 手書き文字: 一覧を見て、描かれている文字を記録する
$PY gen_letters.py $O --split train --reuse                     # 退避した絵があれば先に回す
$PY gen_letters.py $O --split train && $PY gen_letters.py $O --split train --sheet
$PY gen_letters.py $O --split train --read 14=ドドッ --ng 15    # 14は「ドドッ」と描かれている。15は描き直す
$PY gen_letters.py $O --split train --rest-ok                   # 残りは指定どおり
bash resume.sh 8                                                # 合成、枠なし活字、検査、書き出し
```
`--ng` を付けたものは、同じ生成コマンドをもう一度実行すると描き直します。検証用は `--split val` と `output/panels/val` で同じように作ります。

`resume.sh` は最後に `check_set.py` で全コマを調べ、一覧を `output/previews/train_N.png`(1枚20コマ)に作ります。問題が見つかると、番号と理由を表示して止まります。

### 1コマの決まり
- 背景・人物・前景・吹き出し・活字・手書き文字・漫符が、どのコマにも1つ以上入ります。
- 活字の文章は1回だけ使います。`scenes/lines.txt`(吹き出しと枠)と `scenes/plain_lines.txt`(枠のない活字)にあり、検証用は `_val` の付いたファイルです。足りないときは、件数を表示して作り始める前に止まります。在庫は `$PY texts.py --stock` で見られます。
- 手書き文字は、1か所につき1枚をMOSS Imageで描きます。使い回しも反転もしません。言葉は `scenes/letters.txt` にあります。
- 背景の半分は情景、半分は演出背景です(`remix.py` の `EFFECT`)。演出背景も1コマに1枚ずつ作ります。案は `scenes/effects.txt` にあります。
  - 線・ベタ・網点・幾何学柄(集中線、フラッシュ、がっかり線、かけあみ、なわあみなど)は `draw_effects.py` がプログラムで描きます。見本は `$PY draw_effects.py` で作れます。約4割には、うねり・不規則なゆがみ・ねじれ・ふくらみ・傾きのどれかを加えます(割合は `WARP`)。ほかに、2種類の重ねがけ(`LAYER`)、線の抜けとムラ(`UNEVEN`)、線の震え・かすれ・トーンの削り・飛沫(`HAND`)も一部に加えます。
  - 猫・ハート・小花のような繰り返しの柄は、小さなモチーフを1〜2個だけMOSS Imageで描き、`motifs.py` が大きさ・間隔・傾き・下地を変えて並べます。モチーフもコマごとに新しく描きます。
  - 集中線などの中心は、人物の顔、手前の物、コマの中のランダムな位置のどれかに置きます(`gen_effects.py` の `TARGET`)。
  - 炎や墨しぶきのような1枚の絵はMing-Imageが描きます。
- コマの形は `panels.py` の `SHAPES` の割合で決めます。約4割が、断ち切り・斜め・小コマの重なり・角を落とした形・だ円です。
- 人物の大きさは、大・普通・中・小を混ぜます(`remix.py` の `ZOOM`)。作成済みの配置には `$PY rezoom.py output/panels/train` で加えられます。専用の手書き文字に差し替える前に使います。
- コマの約4割は構図を変えます(`shots.py` の `SHOT` と `PICK`)。どアップ、引き、見下ろし、見上げ、向かい合う、背中合わせ、片側を空ける構図と、顔の見えない構図(後ろ姿、手だけ、足元だけ、首から下、目元の隠れた顔、シルエット)があります。手だけ・足元だけ・首から下のコマでは、話し手はコマの外にいる扱いで、しっぽが付きません。試すときは `$PY remix.py --n 30 --shots --out output/try` を使います。
- 人物どうしが絡むコマは、`duo.py` で作成済みのセットの後ろに足します。相手の肩・胸元・顔に手が届く(`touch`)、肩越し(`over`)、手前の人を大きく枠で切って奥の人を小さく置く(`near`)、向かい合う(`facing`)、背中合わせ(`backs`)の5種類で、割合は `KINDS` です。`touch` と `near` の一部には、奥に3人目を足します。`touch` は、腕を横へ伸ばした人物(`scenes/shots.txt` の `reach`)の手先を相手に重ねます。1人ずつ別のレイヤーのままです。作り方:
  `plan.sh` が自動で足します(割合は `DUO=0.12`)。番号を決めて足すときは `$PY duo.py output/panels/train --split train --start 231 --n 30`。続けて `gen_effects.py`、`gen_letters.py`、`resume.sh` を本番と同じように動かします。
- 退避した手書き文字は、`$PY gen_letters.py output/panels/train --split train --reuse` で、まだ絵のない場所へ回せます。
- レイヤーの重なりは、手前から手書き文字と漫符(同格)、活字、吹き出し、前景、人物(持ち物や乗り物を含む)、背景の順です。手書き文字と漫符をまとめた画像は `marks.png` です。
- 手書き文字の位置はばらけさせ、人物と重なることも重ならないこともあります(`remix.py` の `TANGLE`)。空いた場所に置く、重なりを気にせず自由に置く、特大にして自由に置く、コマの枠に掛ける、の4通りで、顔は避けます。
- コマの枠に掛かる手書き文字と漫符は、枠で切らず、枠線の上から外へはみ出させます。ラベルの `breakout` が `true` です。文字が詰まったコマは枠とキャンバスを左右と上へ広げ、文字どうしの間隔を空けます。はみ出した文字がキャンバスに収まらないときは余白を足します。`resume.sh` が `widen.py` で行います(広げる割合は `TIGHT`、端の余白は `MARGIN`)。
- 手書き文字の約2割は、余白に書く細いマーカーの文字です。約1割は、台詞に添えるひとことです(つぶやき、独りごと、補足など、読み飛ばせる言葉)。ひとことは白フチ付きで吹き出しの端に重ねます。縦書きが中心で、位置は台詞を読み終えた側の左と下を多くし、右上もごく少し混ぜます。この割合は [Manga109-s](https://huggingface.co/datasets/hal-utokyo/Manga109-s) を計測した結果を参考にしたもので、Manga109-sの画像は使っていません。吹き出しはそのぶん広げ、活字を反対側へ寄せて、文字どうしを離します(`extras.py` の `SWAP` `EDGE` `aside`)。人物の後ろに回す `behind` の割合は0にしてあります。使う場合、後ろの文字は、レイヤーの順番でも背景と人物の間に入り、まとめた画像は `handwriting_back.png` です。
- 演出背景のうち、全体の15%は白・薄いトーン・足元だけのトーンです(`BLANK`)。
- 普通の台詞と思考の3割は、11文字以上の長い文章にします(`LONG`)。在庫が足りなければ、ある分を全体に散らします。
- 前景の一部は、草木・机の端・カーテンなど、画面の端から入る物にします(`NEAR`)。素材は `scenes/shots.txt` の `row` と `side` です。
- 表情やポーズに合わせて、顔に落ちる影・縦線と、動きの残像・線を加えます(`moods.py`)。
- 見下ろし・見上げの人物には、同じ角度の背景を優先して合わせます。
- 作成済みの配置には、`$PY rezoom.py output/panels/train --restyle` で手書き文字・長い台詞・白い背景・影と動きの線・網点の割合を反映できます。続けて `$PY gen_effects.py output/panels/train --only draw` を実行します。
- 一部のコマに、人物の白フチ(背景のレイヤーに入ります)、淡い情景、回想(波線の枠か、ぼかした縁)、黒い余白を入れます。吹き出しには形の歪み・点線・ふるえた線・内側への切り込み(話し手の側に1本か、飾りとして1〜3本)、活字には強調とふりがなを加えます。割合は `extras.py` で変えます。ふりがなの読みは `scenes/ruby.txt` にあります。
- 白黒のコマの約8割は灰色を網点トーンに置き換え、全体の約3割は紙の色やにじみなど印刷の質感を加えます。吹き出しの連結とはみ出し、足元の影、線の太さの調整も `finish.py` で行います。割合は先頭の定数で変えます。連結した吹き出しは別々のラベルで、同じ `group` の番号が付きます。
- コマの枠線は、太さを変え、手描きの揺れ・二重線・枠なしを混ぜます。情景背景の一部には集中線や流線を重ねます。割合は `extras.py` の `FRAME` と `OVERLAY` で変えます。以前の配置には `$PY extras.py output/panels/train` で加えられます。
- `scenes/reserved_backgrounds.txt` の情景背景は、後で使うための取り置きで、配置には使いません。

### 枠のない活字
コマの1割に、枠も吹き出しもない活字(ナレーション、モノローグ)を足します。`resume.sh` が `add_plain.py` で行い、割合は `RATE=0.1` で変えられます。吹き出し・手書き文字・漫符・顔と重ならない場所に置き、絵柄のある場所では、埋もれないようにフチを付け、細い書体は字も太らせます(`add_plain.py` の `RIM` と `THIN`)。
ラベルの種類は `text` で、紐づく吹き出し(`balloon`)は空、`plain` が `true` です。

### 以前の版で作った配置を使う
`$PY texts.py output/panels/train --split train` で、重複した文章を同じ大きさの新しい文章に差し替え、書体のない文字に書体を割り当てます。`resume.sh` もこれを行います。

### 続きから合成する
配置(`defs/`)が `output/panels/train` と `output/panels/val` にあれば、文章の割り当て、合成、ラベル、キャンバス配置済みデータ(`canvas/`)の書き出しまでを1つのコマンドで進められます。完成済みのコマは飛ばすので、止めても続きから進みます。
```bash
bash resume.sh 8      # 8は同時に動かす数
```

## 出力
| 場所 | 内容 |
|---|---|
| `output/panels/<名前>/samples/000001/` | `input.png`、レイヤー画像、コマの内側のマスク `panel_mask.png`、`label.json`。印刷の質感をかけたコマには加工前の `clean.png` も入る |
| `coco.json` | 領域・bbox・関係(COCO形式) |
| `yolo/` | bboxだけのラベル |
| `layers.jsonl` | レイヤー分解用の一覧 |
| `canvas/` | `export_parquet.py` の出力。`datasets` でそのまま読める形式 |

`canvas/` の `objects` には、次の列が同じ並びで入ります。当てはまらない行は空文字です。

| 列 | 内容 |
|---|---|
| `bbox` `category` `layer` | 範囲、種類、対応するレイヤー名 |
| `text` | 活字の内容 |
| `font` | 活字の書体 |
| `font_size` | 活字の大きさ。完成画像での全角1文字分(px)。活字でない行は0。強調した言葉の大きさは `label` の `emphasis_font_size` |
| `handwriting_text` | 手書き文字の内容。指定した言葉ではなく、実際に描かれている文字 |

コマの形は、1コマにつき次の3列に入ります。どれも枠線の内側を基準にします。座標は画像の左上を原点とするピクセルです。

| 列 | 内容 |
|---|---|
| `panel_bbox` | コマの一番外側を囲む長方形(左上のx、y、幅、高さ) |
| `panel_mask` | コマの内側のマスク画像。完成画像と同じ大きさで、白が内側。斜め・だ円・波線など、どの形でも実際の輪郭どおり |
| `panel_shape` | 形の種類。`rect` `bleed`(断ち切り) `slant_h` `slant_v` `slant`(斜め) `inset`(小コマが重なる) `cut`(角を落とした形) `ellipse` |

同じマスクが、フォルダでは `panel_mask.png`、`label` では `panel` の `segmentation`(COCOのRLE形式)にもあります。

印刷の質感をかけたコマは、`image` が加工後、`image_clean` が加工前の画像です。レイヤーを重ねた結果は加工前の画像と一致します。かけていないコマの `image_clean` は空です。

`label` の吹き出しと活字には、読む順 `order`(右上から左下)と声の種類 `voice` が付きます。`speech`(会話) `speech_no_tail`(しっぽがなく、誰の声か示されていない) `thought`(心の声) `shout`(叫び) `whisper`(ひそひそ声) `weak`(弱った声) `narration`(ナレーション)です。

活字の`ruby` は、ふりがなの一覧です。`{"base": 元の言葉, "ruby": 読み, "start": 本文の何文字目から, "end": 何文字目の前まで, "bbox": ふりがなだけの範囲, "font_size": ふりがなの文字の大きさ}` を並べます。文字の位置は0から数えます。

`label` の `shot` は構図の種類です(`normal` はふつうの構図)。人物には、顔が見えるかを表す `face_visible` が付きます。体の一部だけのコマでは `part`、シルエットでは `silhouette`、顔の影では `face_shadow`、動きの線では `motion` も付きます。吹き出しの `notches` は内側への切り込みの先の座標で、しっぽのかわりに入れたものは `tail` が `notch` になります。ほかの人の声などの吹き出しが顔の2割以上に重なった人物には `face_covered_by`(吹き出しの `name` と、隠れた割合)が付きます。手書き文字の `style` は、擬音や叫びなどの書き文字が `lettering`、細いマーカーの書き込みが `marker` です。台詞に添えて吹き出しに重ねた書き込みには `on_balloon`(重なっている吹き出しの `name`)が付きます。活字とは別の `handwriting` として数えます。手書き文字の `behind` は、人物の後ろにあるかを表します。

種類の定義、割合の設定、合格基準は `skills/manga-panel-labels/SKILL.md` にあります。

## 公開する
```bash
$PY publish_hf.py build                # output/hf/ に一式を作り、読み直して確かめる
$PY publish_hf.py upload --repo 持ち主/名前          # 置くファイルと消すファイルを表示する。--yes を付けると実行する
```
説明書のひな形は `hf_readme.md` です。

## Claude Codeで使う
```bash
mkdir -p ~/.claude/skills && cp -r skills/* ~/.claude/skills/
```
「コマのデータセットを2000枚作って」のように頼めます。

## ライセンス
- プログラムと文章: [MIT-0](LICENSE)。表示なしで自由に使えます
- 生成した素材とデータセット: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.ja)。AIで生成した画像です
- `fonts/`: Noto Sans JP、Noto Serif JP。[SIL Open Font License 1.1](fonts/OFL.txt)
- 斜めのコマの角度は [ComfyUI-MossPanelDataset](https://github.com/sepiablue-ai/ComfyUI-MossPanelDataset)(MIT)のコマ割りを数えた範囲を参考にしました
- モデル: それぞれの配布元のライセンスに従います。Ming-ImageはMIT、MOSS ImageはApache 2.0です

配布中の素材の `scenes/mouths_auto.json` は、MetaのSAM 3.1で測った値です。
