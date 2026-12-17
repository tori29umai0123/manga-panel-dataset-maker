# manga-panel-dataset-maker

データセット **manga-panel-dataset** を作るプログラムです。漫画のコマを合成し、**レイヤー分解**と**領域・bbox検出**の両方に使える学習データを作ります。
素材(人物・背景・前景・手書き文字・漫符)は文章の指定だけで画像生成モデルに描かせ、Pythonで組み合わせます。1コマごとに、完成画像、透過レイヤー、ラベル、重なりと話者の関係が出力されます。

![合成したコマ](docs/sample.jpg)

ラベルを重ねた確認画像: [docs/labels.jpg](docs/labels.jpg)

## 必要なもの
- Python 3.11以上。合成とラベルの書き出しはCPUだけで動きます
- 素材を新しく作る場合: [ComfyUI](https://github.com/comfyanonymous/ComfyUI) の新しい版とNVIDIAのGPU。標準のノードだけを使います

動作を確認した環境は Windows 11、Python 3.13、ComfyUI 0.48.0、RTX 5090 です。下のコマンドはLinux(DGX Sparkを含む)向けに書いています。Windowsでは Git Bash を使い、`.venv/bin/python` を `.venv/Scripts/python` に読み替えます。

## 1. 準備
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PYTHONUTF8=1 PY=.venv/bin/python
cp config.example.json config.json            # ComfyUIのアドレスを書く
.venv/bin/pip install huggingface_hub
.venv/bin/hf download tori29umai/manga-panel-dataset --repo-type dataset --local-dir hf
for f in assets defs samples; do tar -xf hf/manga-panel-$f.tar; done      # output/ ができる
$PY check_setup.py
```
部品・配置情報・完成したコマは、Hugging Faceの [manga-panel-dataset](https://huggingface.co/datasets/tori29umai/manga-panel-dataset) にあります。

コマンドはすべて、このフォルダで実行します。素材を展開していれば、ComfyUIの準備前でも手順3に進めます。

### モデル(素材を新しく作る場合)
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

### 配布している2,200コマの続きを合成する
```bash
bash resume.sh 8      # 8は同時に動かす数
```
完成済みのコマは飛ばします。止めても、同じコマンドで続きから進みます。ラベルと、素材1つ=1枚のキャンバス配置済みデータ(`canvas/`)まで書き出します。

## 2. 素材を増やす(任意)
```bash
$PY gen_people.py && $PY gen_people.py --sheet && $PY find_mouths.py
$PY gen_places.py && $PY gen_places.py --sheet
$PY gen_marks.py --hand 400 --sym 200 --seeds 3 && $PY gen_marks.py --sheet
```
途中で止めても、同じコマンドで続きから進みます。一覧は `output/previews/` にできます。使う素材の選び方は `skills/manga-panel-labels/SKILL.md` にあります。

## 3. コマを作る
まず24枚で確かめます。
```bash
O=output/panels/test24
$PY remix.py --n 24 --seed 91 --out $O
$PY compose_set.py "$O/defs/*.json" --out $O
$PY export_labels.py $O && $PY export_labels.py $O --view 24     # output/previews/labels_N.png
```
新しい2,000枚を作る(約22GB。配布分と分けるため `--seed` と保存先を変える):
```bash

for i in 0 1 2 3 4 5; do $PY remix.py --n 2000 --seed 2 --out output/panels/train2 --part $i/6 > output/logs/remix_$i.log 2>&1 & done; wait
for i in 0 1 2 3; do $PY compose_set.py "output/panels/train2/defs/*.json" --out output/panels/train2 --part $i/4 > output/logs/set_$i.log 2>&1 & done; wait
$PY export_labels.py output/panels/train2
```
検証用は `--split val` を付け、保存先を変えて同じように作ります。学習用とは別の素材が使われます。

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
