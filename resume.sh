#!/usr/bin/env bash
# 配置情報の続きから合成し、ラベルとParquetを書き出す。止めても、同じコマンドで続きから進む。
# usage: bash resume.sh [同時に動かす数]     例: bash resume.sh 12
set -eu
cd "$(dirname "$0")"; export PYTHONUTF8=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
J=${1:-8}; PY=${PY:-.venv/bin/python}
if [ ! -x "$PY" ]; then python3 -m venv .venv; .venv/bin/pip install -q -r requirements.txt; fi
mkdir -p output/logs; trap 'kill $(jobs -p) 2>/dev/null || true' INT TERM
for s in train val; do
  n=$(ls output/panels/$s/defs | wc -l)
  echo "$s: 完成 $(find output/panels/$s/samples -name label.json 2>/dev/null | wc -l) / $n"
  for i in $(seq 0 $((J-1))); do "$PY" compose_set.py "output/panels/$s/defs/*.json" --out output/panels/$s --part $i/$J > output/logs/set_${s}_$i.log 2>&1 & done; wait
  grep -hE "NG|FAILED|Error" output/logs/set_${s}_*.log || true
  echo "$s: 完成 $(find output/panels/$s/samples -name label.json | wc -l) / $n"
  "$PY" export_labels.py output/panels/$s
  "$PY" export_parquet.py output/panels/$s --out canvas --split $s
done
