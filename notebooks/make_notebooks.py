"""Writes the notebooks of this repository (run from anywhere).

01_quickstart.ipynb        OPE-means vs an OKMeans-style pipeline on synthetic data with outliers, 10 seeds, ~1 min on any CPU
02_results_analysis.ipynb  every headline number of the report from the raw per-run results, no clustering run
"""
import json, os

HF_REPO = "Nabidnur/OPE-means"
HERE = os.path.dirname(os.path.abspath(__file__))

SETUP = (f"# Get the code (skip when running inside a clone of this repository)\n"
         "import os, sys, subprocess\n"
         "if not os.path.exists('aries') and os.path.exists('../aries'):\n"
         "    os.chdir('..')                      # opened from notebooks/ inside a clone\n"
         "if not os.path.exists('aries'):\n"
         "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'], check=True)\n"
         "    from huggingface_hub import snapshot_download\n"
         f"    root = snapshot_download('{HF_REPO}', local_dir='opemeans_repo')\n"
         "    os.chdir(root)\n"
         "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '-r', 'requirements.txt'], check=True)\n"
         "sys.path.insert(0, os.getcwd()); print('ready')")


def nb(cells, path):
    out = {"cells": [{"cell_type": t, "metadata": {}, "source": s.strip("\n").splitlines(keepends=True),
                      **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
           "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                        "language_info": {"name": "python"}},
           "nbformat": 4, "nbformat_minor": 5}
    json.dump(out, open(os.path.join(HERE, path), "w"), indent=1)
    print("wrote", path)


nb([
    ("markdown", """
# OPE-means quickstart

Robust k-means: choose `k` centres and drop the `z` farthest points as outliers, minimising the k-means cost of the
rest. OKMeans (Jiang & Zhou, NeurIPS 2026) filters outliers with a K-nearest-neighbour score and then runs one draw of
k-means++ and Lloyd, so its answer depends on the seed. OPE-means replaces that draw by an exhaustive, exactly scored
swap search. This notebook shows the difference on synthetic data (9 Gaussian clusters + 1% uniform outliers) in
about a minute. The real benchmark (the authors' own code, 10 datasets) is in `02_results_analysis.ipynb` and the report.
"""),
    ("code", SETUP),
    ("code", """
import time, numpy as np, faiss
from aries.opemeans import ope_means, OPE_V5, robust_cost

rng = np.random.default_rng(0)
mu = rng.uniform(-12, 12, (9, 8)); sizes = rng.integers(2000, 9000, 9)
X = np.vstack([m + rng.normal(0, 1.0, (s, 8)) for m, s in zip(mu, sizes)])
z = int(0.01 * len(X)); X = np.vstack([X, rng.uniform(-20, 20, (z, 8))]).astype(np.float32); k = 9
print(f"n = {len(X):,} rows, d = 8, k = {k}, z = {z} outliers")
"""),
    ("code", """
def okmeans_style(X, k, z, seed):
    # the OKMeans recipe: drop the z rows with the largest 2z-th-neighbour distance, then k-means++ and Lloyd
    r = np.random.default_rng(seed)
    D, _ = faiss.knn(X, X, 2 * z + 1)
    Y = np.delete(X, np.argsort(-D[:, -1])[:z], axis=0).astype(np.float64)
    C = [Y[r.integers(len(Y))]]; d2 = ((Y - C[0]) ** 2).sum(1)
    for _ in range(1, k):
        c = r.choice(len(Y), p=d2 / d2.sum()); C.append(Y[c]); d2 = np.minimum(d2, ((Y - Y[c]) ** 2).sum(1))
    C = np.array(C)
    for _ in range(100):
        lab = faiss.knn(Y.astype(np.float32), C.astype(np.float32), 1)[1][:, 0]
        Cn = np.array([Y[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(Cn, C): break
        C = Cn
    return C

res = {"OKMeans-style": [], "OPE-means v5": []}
for seed in range(10):
    t = time.time(); C = okmeans_style(X, k, z, seed); res["OKMeans-style"].append((robust_cost(X, C, z), time.time() - t))
    t = time.time(); C, _, _ = ope_means(X, k, z, seed=seed, **OPE_V5); res["OPE-means v5"].append((robust_cost(X, C, z), time.time() - t))
for name, v in res.items():
    c = np.array([a for a, _ in v]); s = np.mean([b for _, b in v])
    print(f"{name:14s} best {c.min():.6e}  mean {c.mean():.6e}  worst {c.max():.6e}  ({s:.2f} s per run)")
"""),
    ("code", """
import matplotlib.pyplot as plt
best = min(a for v in res.values() for a, _ in v)
fig, ax = plt.subplots(figsize=(7, 2.6))
for i, (name, v) in enumerate(res.items()):
    ax.scatter([100 * (a / best - 1) for a, _ in v], [i] * len(v), s=40, alpha=0.7,
               color=["#DD7A1E", "#0E8C8C"][i])
ax.set_yticks([0, 1]); ax.set_yticklabels(list(res)); ax.set_xscale("symlog", linthresh=0.01)
ax.set_xlabel("robust cost above the best run (%)"); ax.set_title("10 seeds each: the seed lottery and its absence")
plt.tight_layout(); plt.show()
"""),
    ("markdown", """
On data like this, some k-means++ draws put two centres in one cluster and one centre between two; Lloyd's mean
updates cannot repair that, and the seed decides. OPE-means tries every split+delete and delete+re-seed move, scores
all of them exactly with the eclipse kernel, and keeps going until no move helps, so every seed ends at the same
solution. (Timing here is not comparable to the authors' code: this simplified pipeline runs exact KNN on all rows instead of a coreset; see the report for timing with the authors' own code.) To run it on the paper's datasets: `python benchmarks/get_robust_data.py DATA_DIR`, then
`python benchmarks/ope_dev.py DATA_DIR SKIN-10 --variant v5 "$(python -c 'import json; from aries.opemeans import OPE_V5; print(json.dumps(OPE_V5))')"`.
"""),
], "01_quickstart.ipynb")

nb([
    ("markdown", """
# OPE-means: every headline number from the raw results

Loads the per-run result files in `results/` (the authors' code: `results/final_ope/official_*.json`; OPE-means v5:
`results/final_ope_v5/ope_*.jsonl`) and recomputes the report's main claims. No clustering is run.
"""),
    ("code", SETUP),
    ("code", """
import glob, json, numpy as np
from collections import defaultdict
ALL = ["SHUTTLE", "SKIN-5", "SKIN-10", "KDDFULL", "SUSY-5", "SUSY-10", "COVTYPE-5", "COVTYPE-10", "DEEP-5", "DEEP-10"]
ope = defaultdict(dict); base = defaultdict(dict)
for f in glob.glob("results/final_ope_v5/ope_*.jsonl"):
    for l in open(f):
        r = json.loads(l); ope[r["dataset"]][r["seed"]] = r
for f in glob.glob("results/final_ope/official_*.json"):
    d = json.load(open(f))
    for r in (d["results"] if isinstance(d, dict) else d):
        if r["status"] == "completed":
            base[(r["dataset"], r["algorithm"])][r["seed"]] = r
print(len(ope), "datasets;", sum(len(v) for v in base.values()), "baseline runs")
"""),
    ("code", """
paired = []
print(f"{'dataset':11s} {'OPE mean':>12s} {'OKMeans mean':>13s} {'vs OKMeans':>10s} {'wins':>8s} {'OPE worst vs best baseline run':>30s}")
for ds in ALL:
    o = ope[ds]; algs = [a for (d, a) in base if d == ds]
    wins = sum(o[s]["cost"] < base[(ds, a)][s]["cost"] for a in algs for s in base[(ds, a)])
    n = sum(len(base[(ds, a)]) for a in algs)
    paired += [100 * (base[(ds, a)][s]["cost"] / o[s]["cost"] - 1) for a in algs for s in base[(ds, a)]]
    red = np.mean([100 * (1 - o[s]["cost"] / base[(ds, "OKMeans")][s]["cost"]) for s in o])
    bmin = min(r["cost"] for a in algs for r in base[(ds, a)].values())
    worst = max(r["cost"] for r in o.values())
    print(f"{ds:11s} {np.mean([r['cost'] for r in o.values()]):12.5e} {np.mean([r['cost'] for r in base[(ds, 'OKMeans')].values()]):13.5e} "
          f"{-red:+9.2f}% {wins:>4d}/{n:<3d} {100 * (worst / bmin - 1):+29.3f}%")
print(f"\\npaired runs won: {sum(p > 0 for p in paired)}/{len(paired)}; smallest margin {min(paired):.3f}%; median {np.median(paired):.1f}%")
"""),
    ("code", """
import matplotlib.pyplot as plt
ALG = ["KMeans++", "OKMeans", "OKMeans2", "OKMeansFAISS", "OKMeans2FAISS", "TIKMeans"]
COL = ["#8A94A6", "#DD7A1E", "#C4413A", "#3567D6", "#16233F", "#0E8C8C"]
fig, ax = plt.subplots(figsize=(9, 5))
for j, ds in enumerate(ALL):
    for i, a in enumerate(ALG):
        v = [100 * (r["cost"] / ope[ds][s]["cost"] - 1) for s, r in base.get((ds, a), {}).items()]
        ax.scatter(v, [j + (i - 2.5) * 0.11] * len(v), s=12, color=COL[i], label=a if j == 0 else None)
ax.set_xscale("log"); ax.set_yticks(range(10)); ax.set_yticklabels(ALL); ax.invert_yaxis()
ax.set_xlabel("baseline cost above OPE-means on the same seed (%, log)"); ax.legend(fontsize=8, ncol=3)
ax.set_title("every paired run (authors' code, the paper's 10 seeds)"); plt.tight_layout(); plt.show()
"""),
    ("code", """
# time per run (4 threads): OPE-means vs the fastest OKMeans variant
for ds in ALL:
    t_ope = np.mean([r["seconds"] for r in ope[ds].values()])
    t_f = np.mean([r["time_s"] for r in base[(ds, "OKMeansFAISS")].values()])
    print(f"{ds:11s} OPE-means {t_ope:6.1f} s   OKMeans (FAISS) {t_f:6.1f} s   ratio {t_ope / t_f:4.2f}")
"""),
], "02_results_analysis.ipynb")
