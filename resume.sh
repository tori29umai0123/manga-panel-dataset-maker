#!/usr/bin/env bash
# 配置情報の続きから、文章と書体の割り当て、合成、枠なし活字の追加、検査、ラベルとParquetの書き出しまでを行う。止めても、同じコマンドで続きから進む。
# 先に、手書き文字(gen_letters.py)と演出背景(gen_effects.py)を作り終えておく。足りないときは合成の前に止まる
# usage: bash resume.sh [同時に動かす数]     例: bash resume.sh 12     枠なし活字の割合は RATE=0.1、対象は SPLITS="train val" で変えられる
set -eu
cd "$(dirname "$0")"; export PYTHONUTF8=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
J=${1:-8}; PY=${PY:-.venv/bin/python}; RATE=${RATE:-0.1}
if [ ! -x "$PY" ]; then python3 -m venv .venv; .venv/bin/pip install -q -r requirements.txt; fi
mkdir -p output/logs; trap 'kill $(jobs -p) 2>/dev/null || true' INT TERM
count() { find "output/panels/$1/samples" -name label.json 2>/dev/null | wc -l; }
compose() {   # 未完成のコマだけを合成する。全部そろわなければ止める
  for i in $(seq 0 $((J-1))); do "$PY" compose_set.py "output/panels/$1/defs/*.json" --out "output/panels/$1" --part "$i/$J" > "output/logs/set_$1_$2_$i.log" 2>&1 & done; wait
  grep -hE "NG|FAILED|Error" output/logs/set_"$1"_"$2"_*.log || true
  echo "$1: 完成 $(count "$1") / $n"
  [ "$(count "$1")" -eq "$n" ] || { echo "合成できないコマがあります。output/logs/set_$1_$2_*.log を見てください。"; exit 1; }
}
for s in ${SPLITS:-train val}; do
  n=$(ls output/panels/$s/defs | wc -l)
  echo "$s: 完成 $(count $s) / $n"
  "$PY" texts.py output/panels/$s --split $s          # 文章の重複をなくし、書体を割り当てる
  "$PY" widen.py output/panels/$s --jobs "$J"          # 文字が詰まったコマの枠を広げ、枠に掛かる描き文字の余白を作る(1コマに1回だけ)
  "$PY" gen_letters.py output/panels/$s --split $s --place   # 手書き文字を、1か所専用の画像に替える
  compose $s base
  "$PY" add_plain.py output/panels/$s --rate "$RATE"   # 枠のない活字を足す
  compose $s plain
  "$PY" texts.py output/panels/$s --split $s --check
  "$PY" export_labels.py output/panels/$s
  "$PY" check_set.py output/panels/$s --jobs "$J"       # 最終検査と、全コマの一覧
  "$PY" export_parquet.py output/panels/$s --out canvas --split $s
done
