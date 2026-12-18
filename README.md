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

新規の配置作成時と `add_plain.py` での活字追加時に、テキストごとにランダムに書体を選びます。
候補は配置済みの追加書体と、従来の絵柄別設定（`noto`）で、選択確率は均等です。
選択結果は配置定義の `speech[].font` と text ラベルの `font` に保存します。
再合成には記録された書体が必要です。`font` のない既存の定義には従来の設定を使います。

### モデル
| 用途 | 配布元 | ファイル | `ComfyUI/models/` の中の置き場所 |
|---|---|---|---|
| 人物・背景・前景 | [Comfy-Org/Ming-Image](https://huggingface.co/Comfy-Org/Ming-Image) | `ming_image_0.2_design_int8_convrot.safetensors` | `diffusion_models/` |
| | | `ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors` | `text_encoders/` |
| | | `ming_image_vae_bf16.safetensors` | `vae/` |
| 手書き文字・漫符 | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) | `moss_image_sft_int8_convrot.safetensors` | `diffusion_models/` |
| | | `qwen3.5_9b_w4a8_gptq.safetensors` | `text_encoders/` |
| | | `flux2-vae_small.safetensors` | `vae/` |
| 口と頭の位置 | [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1) | `sam3.1_multiplex_fp16.safetensors` | `checkpoints/` |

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
$PY gen_marks.py --hand 400 --sym 200 --seeds 3 && $PY gen_marks.py --sheet
```
途中で止めても、同じコマンドで続きから進みます。少しだけ試すときは、`gen_people.py` と `gen_places.py` に `--first 48` を付けます。

できた素材は `output/previews/` の一覧を見て、使うものを選びます。選び方は `skills/manga-panel-labels/SKILL.md` にあります。手書き文字と漫符は、`.json` の `pass` を `true` にしたものが使われます。

最後に、人物の口と頭の位置を測ります。`scenes/mouths_auto.json` には前に測った値が入っているので、空にしてから測ります。
```bash
echo '{}' > scenes/mouths_auto.json && $PY find_mouths.py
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
2,000枚を作る(約22GB):
```bash
mkdir -p output/logs
for i in 0 1 2 3 4 5; do $PY remix.py --n 2000 --split train --part $i/6 > output/logs/remix_$i.log 2>&1 & done; wait
for i in 0 1 2 3; do $PY compose_set.py "output/panels/train/defs/*.json" --out output/panels/train --part $i/4 > output/logs/set_$i.log 2>&1 & done; wait
$PY export_labels.py output/panels/train
```
検証用は `--split val` を付け、保存先を `output/panels/val` にして同じように作ります。学習用とは別の素材が使われます。

### 枠のない活字を足す
合成済みのコマの一部に、枠も吹き出しもない活字(ナレーション、モノローグ)を足します。吹き出し・手書き文字・漫符・顔と重ならない場所に置き、絵柄のある場所ではフチを付けます。文は `scenes/plain_lines.txt` にあります。
```bash
$PY add_plain.py output/panels/train --rate 0.1                      # 1割のコマの配置に活字を足す
$PY compose_set.py "output/panels/train/defs/*.json" --out output/panels/train   # 足したコマだけ合成し直す
$PY export_labels.py output/panels/train
```
ラベルの種類は `text` で、紐づく吹き出し(`balloon`)は空、`plain` が `true` です。

### 完成済みのコマを書体を変えて作り直す

[追加フォント](#追加フォント任意)を配置してから、次の手順で新しいフォルダに出力します。
元の素材、台詞、位置、既存の枠なし活字は引き継ぎ、未合成の定義は対象外です。
書体の組み合わせを変えるには最初のコマンドに `--seed 2` などを付けます。

```bash
SRC=output/panels/train
DST=output/rebuilt/train
$PY rebuild_fonts.py "$SRC" "$DST"
$PY compose_set.py "$DST/defs/*.json" --out "$DST"
$PY add_plain.py "$DST" --rate 0.1
$PY compose_set.py "$DST/defs/*.json" --out "$DST"
$PY rebuild_fonts.py "$SRC" "$DST" --check --rate 0.1 && $PY export_labels.py "$DST"
```

`add_plain.py` は不足分だけを追加します。すでに目標の割合を超えている場合は削除しません。
`--check` は元のコマID、ラベルの検査結果、文字列と書体、枠なし活字の割合と他の文字・吹き出し・漫符との重なりを確認します。

### 続きから合成する
配置(`defs/`)が `output/panels/train` と `output/panels/val` にあれば、合成からラベル、キャンバス配置済みデータ(`canvas/`)の書き出しまでを1つのコマンドで進められます。完成済みのコマは飛ばすので、止めても続きから進みます。
```bash
bash resume.sh 8      # 8は同時に動かす数
```

## 出力
| 場所 | 内容 |
|---|---|
| `output/panels/<名前>/samples/000001/` | `input.png`、レイヤー画像、`label.json` |
| `coco.json` | 領域・bbox・関係(COCO形式) |
| `yolo/` | bboxだけのラベル |
| `layers.jsonl` | レイヤー分解用の一覧 |
| `canvas/` | `export_parquet.py` の出力。`datasets` でそのまま読める形式 |

種類の定義、割合の設定、合格基準は `skills/manga-panel-labels/SKILL.md` にあります。

## Claude Codeで使う
```bash
mkdir -p ~/.claude/skills && cp -r skills/* ~/.claude/skills/
```
「コマのデータセットを2000枚作って」のように頼めます。

## ライセンス
- プログラムと文章: [MIT-0](LICENSE)。表示なしで自由に使えます
- 生成した素材とデータセット: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.ja)。AIで生成した画像です
- `fonts/`: Noto Sans JP、Noto Serif JP。[SIL Open Font License 1.1](fonts/OFL.txt)
- モデル: それぞれの配布元のライセンスに従います。Ming-ImageはMIT、MOSS ImageはApache 2.0、SAM 3.1はSAM Licenseです

口と頭の位置の測定にはMetaのSAM 3.1を使いました。
