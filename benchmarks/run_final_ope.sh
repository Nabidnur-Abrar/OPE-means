#!/usr/bin/env bash
# ARIES #2 final confirmation: OPE-means vs the authors' own code, one session, one machine, 4 threads each.
# Usage: bash benchmarks/run_final_ope.sh DATA_DIR OFFICIAL_CLONE [THREADS]
#   DATA_DIR       the .npz files of get_robust_data.py (6 paper datasets) and get_heldout_data.py (4 held-out)
#   OFFICIAL_CLONE github.com/MasterZhou1/Robust-Clustering at d820666, after patch_official_memory.py
# The paper's 10 seeds; held-out datasets are run here for the first time. Resumable: finished pairs are skipped.
set -uo pipefail
DATA=$1; OFF=$2; T=${3:-4}
cd "$(dirname "$0")/.."
R=results/final_ope; mkdir -p $R
SEEDS="42 123 456 789 1024 1337 2048 3141 4200 5318"
PAPER="SHUTTLE SKIN-5 SKIN-10 KDDFULL SUSY-5 SUSY-10"
HELDOUT="COVTYPE-5 COVTYPE-10 DEEP-5 DEEP-10"
V2='{"ls": {"fast_top": 10, "fast": "tidal", "top": 1, "moves": "both", "tidal_stop": 1e-4}, "starts": "auto", "max_moves": 0, "sample": 500000, "seed_n": 50000, "select": "full"}'   # = OPE_V3

# 1. OPE-means (frozen configuration), every dataset, the paper's seeds
for ds in $PAPER $HELDOUT; do
  [ -f $R/ope_$ds.jsonl ] && [ "$(wc -l < $R/ope_$ds.jsonl)" -ge 10 ] && continue
  rm -f $R/ope_$ds.jsonl
  NUMBA_NUM_THREADS=$T python -I benchmarks/ope_dev.py "$DATA" $ds --variant opemeans "$V2" \
    --seeds $SEEDS --threads $T --out $R/ope_$ds.jsonl
done

# 2. The authors' code: their main algorithms, every dataset, same session (one algorithm per process so that an
#    out-of-memory kill cannot take the others down)
python benchmarks/patch_official_memory.py "$OFF"
ln -sf "$(readlink -f "$DATA")"/*.npz "$OFF/dataset/processed/" 2>/dev/null || true
for ds in $PAPER $HELDOUT; do
  for a in OKMeansFAISS OKMeans2FAISS OKMeans OKMeans2 TIKMeans KMeans++; do
    out=$(readlink -f $R)/official_${ds}_${a}.json
    [ -f "$out" ] && grep -q '"completed"' "$out" && continue
    (cd "$OFF" && OMP_NUM_THREADS=$T python experiments/parallel_benchmark.py --datasets $ds --algorithms $a \
       --seeds $SEEDS --workers 1 --threads $T --output "$out" > /dev/null 2>&1)
    echo "$ds $a done"
  done
done
echo FINAL-OPE-DONE
