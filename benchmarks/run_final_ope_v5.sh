#!/usr/bin/env bash
# OPE-means v4 and v5 on the paper's 10 seeds, all 10 datasets (results/final_ope_v4/, results/final_ope_v5/).
# The official baselines are those of run_final_ope.sh (results/final_ope/). Each version was frozen before this ran.
# Usage: bash benchmarks/run_final_ope_v5.sh DATA_DIR [THREADS]
set -uo pipefail
DATA=$1; T=${2:-4}
cd "$(dirname "$0")/.."
SEEDS="42 123 456 789 1024 1337 2048 3141 4200 5318"
ALL="SHUTTLE SKIN-5 SKIN-10 KDDFULL SUSY-5 SUSY-10 COVTYPE-5 COVTYPE-10 DEEP-5 DEEP-10"
for V in OPE_V4 OPE_V5; do
  v=$(echo $V | tr 'A-Z' 'a-z'); R=results/final_$v; mkdir -p $R          # results/final_ope_v4, _v5
  CFG=$(python -I -c "import json,sys; sys.path.insert(0,'.'); from aries import opemeans as o; print(json.dumps(o.$V))")
  for ds in $ALL; do
    [ -f $R/ope_$ds.jsonl ] && [ "$(wc -l < $R/ope_$ds.jsonl)" -ge 10 ] && continue
    rm -f $R/ope_$ds.jsonl
    NUMBA_NUM_THREADS=$T python -I benchmarks/ope_dev.py "$DATA" $ds --variant opemeans_${v#ope_} "$CFG" \
      --seeds $SEEDS --threads $T --out $R/ope_$ds.jsonl
  done
done
