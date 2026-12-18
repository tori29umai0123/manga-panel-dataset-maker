#!/usr/bin/env bash
# 指定したコマ数になるまで、配置を決める。ふつうの構図(remix.py)のあとに、人物どうしが絡むコマ(duo.py)を続ける。作成済みの番号は変えない。
# usage: bash plan.sh コマ数 [同時に動かす数]      例: bash plan.sh 2000 6     SPLIT=val で検証用、DUO=0.12 で絡むコマの割合、OUT=フォルダ で置き場所を変えられる
set -eu
cd "$(dirname "$0")"; export PYTHONUTF8=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
N=${1:?コマ数を指定してください}; J=${2:-6}; PY=${PY:-.venv/bin/python}; SPLIT=${SPLIT:-train}; DUO=${DUO:-0.12}; O=${OUT:-output/panels/$SPLIT}
mkdir -p "$O/defs" output/logs; have=$(find "$O/defs" -name '*.json' | wc -l); new=$((N-have))
[ "$new" -gt 0 ] || { echo "すでに $have コマあります。"; exit 0; }
[ "$have" -eq 0 ] || cp -r "$O/defs" "output/backup_defs_${SPLIT}_$(date +%Y%m%d_%H%M%S)"      # 控え
m=$("$PY" -c "print(round($new*$DUO))"); r=$((N-m))
for i in $(seq 0 $((J-1))); do "$PY" remix.py --n "$r" --split "$SPLIT" --out "$O" --part "$i/$J" > "output/logs/plan_${SPLIT}_$i.log" 2>&1 & done; wait
# --seed を開始番号にして、足すたびに違う組み合わせにする
[ "$m" -eq 0 ] || "$PY" duo.py "$O" --split "$SPLIT" --start $((r+1)) --n "$m" --seed $((r+1)) > "output/logs/plan_${SPLIT}_duo.log" 2>&1
k=$(find "$O/defs" -name '*.json' | wc -l); echo "配置 $k / $N(ふつう $r まで、絡み $m)"
[ "$k" -eq "$N" ] || { echo "置けなかったコマがあります:"; grep -hE "配置できない|Error|足りません" output/logs/plan_"$SPLIT"_*.log || true; exit 1; }
