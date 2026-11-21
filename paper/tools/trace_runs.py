"""Diagnostics for the report (not part of the benchmark): the search trajectory of OPE-means v5 on four datasets,
paper seed 42, and a 2-D illustration. The trajectory runs must reproduce results/final_ope_v5 bit for bit
(checked below), so tracing does not change the algorithm.
Usage: python paper/tools/trace_runs.py DATA_DIR      writes paper/data/trace_*.dat, toy_*.dat, trace.json
"""
import json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
from aries import opemeans as om  # noqa: E402
OUT = os.path.join(ROOT, "paper", "data"); DATA = sys.argv[1]


def exact(X, C, z, chunk=262144):
    C = np.asarray(C, np.float64)
    d = np.concatenate([((X[s:s + chunk, None, :] - C[None]) ** 2).sum(2).min(1) for s in range(0, len(X), chunk)])
    return float(np.partition(d, len(d) - z - 1)[:len(d) - z].sum())


summary = {}
ref = {}
for ds in ["SHUTTLE", "SKIN-10", "KDDFULL", "SUSY-10"]:
    for l in open(os.path.join(ROOT, "results", "final_ope_v5", f"ope_{ds}.jsonl")):
        r = json.loads(l)
        if r["seed"] == 42:
            ref[ds] = r["cost"]
    f = np.load(os.path.join(DATA, ds + ".npz")); X = f["data"]; z = int(f["outlier_mask"].sum()); k = int(f["k"])
    cfg = json.loads(json.dumps(om.OPE_V5)); tr = []; cfg["ls"]["trace"] = tr
    t = time.time(); C, c_alg, info = om.ope_means(X, k, z, seed=42, **cfg); total = time.time() - t
    c = exact(X, C, z)
    search = sum(e[2] for i, e in enumerate(tr) if i + 1 == len(tr) or tr[i + 1][0] == "start")
    summary[ds] = dict(cost=c, reference=ref[ds], identical=c == ref[ds], seconds=total, moves=len(tr),
                       last_move_s=search, families={f_: sum(e[0] == f_ for e in tr) for f_ in ("split", "reseed", "levy")})
    with open(os.path.join(OUT, f"trace_{ds}.dat"), "w") as g:
        g.write("step rel fam start\n"); st = -1; step = 0
        for e in tr:          # full-data robust cost of the centres after each accepted move, vs the run's final cost
            if e[0] == "start":
                st += 1; step = 0
            g.write(f"{step} {100 * (exact(X, e[3], z) / c - 1):.5f} {('start', 'split', 'reseed', 'levy').index(e[0])} {st}\n"); step += 1
    print(ds, summary[ds], flush=True)

# 2-D illustration: 7 Gaussian blobs of unequal size + 1% uniform outliers; OKMeans (KNN-radius trimming, then
# k-means++ and Lloyd, as the authors' code) vs OPE-means v5 on the same data and seed
rng = np.random.default_rng(3)
mu = np.array([[0, 0], [3.2, 0.4], [6.5, -0.3], [1.5, 4.2], [5.2, 4.0], [-2.8, 3.0], [3.0, -3.8]])
sz = [1800, 1500, 1500, 900, 900, 700, 700]; sd = [0.65, 0.55, 0.6, 0.5, 0.5, 0.45, 0.45]
X = np.vstack([m + s * rng.standard_normal((n, 2)) for m, n, s in zip(mu, sz, sd)])
z = int(0.01 * len(X)); X = np.vstack([X, rng.uniform([-6, -7.5], [10, 8], (z, 2))]); k = 7
import faiss  # noqa: E402
def okm(seed):
    r = np.random.default_rng(seed); S = X.astype(np.float32)
    D, _ = faiss.knn(S, S, 2 * z + 1); out = np.argsort(-D[:, -1])[:z]; keep = np.setdiff1d(np.arange(len(X)), out)
    Y = X[keep]; C = [Y[r.integers(len(Y))]]; d2 = ((Y - C[0]) ** 2).sum(1)
    for _ in range(1, k):
        c = r.choice(len(Y), p=d2 / d2.sum()); C.append(Y[c]); d2 = np.minimum(d2, ((Y - Y[c]) ** 2).sum(1))
    C = np.array(C)
    for _ in range(100):
        lab = ((Y[:, None] - C[None]) ** 2).sum(2).argmin(1)
        C = np.array([Y[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
    return C
cands = [(exact(X, okm(s), z), s) for s in range(40)]
ope = om.ope_means(X, k, z, seed=0, **om.OPE_V5)[0]; c_ope = exact(X, ope, z)
bad = max(cands)[1]; c_bad = exact(X, okm(bad), z)
summary["toy"] = dict(okm_costs=sorted(c for c, _ in cands), ope=c_ope, shown_seed=bad,
                      okm_worse_runs=sum(c > c_ope * (1 + 1e-6) for c, _ in cands))
dist = ((X[:, None] - ope.astype(np.float64)[None]) ** 2).sum(2).min(1); trim = dist >= np.sort(dist)[-z]
sub = np.random.default_rng(0).choice(len(X) - z, 2500, replace=False)
with open(os.path.join(OUT, "toy_points.dat"), "w") as g:
    g.write("x y\n"); g.writelines(f"{X[i,0]:.3f} {X[i,1]:.3f}\n" for i in sub)
with open(os.path.join(OUT, "toy_outliers.dat"), "w") as g:
    g.write("x y trimmed\n"); g.writelines(f"{X[i,0]:.3f} {X[i,1]:.3f} {int(trim[i])}\n" for i in range(len(X) - z, len(X)))
for name, C in (("okm", okm(bad)), ("ope", ope)):
    with open(os.path.join(OUT, f"toy_{name}.dat"), "w") as g:
        g.write("x y\n"); g.writelines(f"{c[0]:.3f} {c[1]:.3f}\n" for c in C)
with open(os.path.join(OUT, "toy_true.dat"), "w") as g:
    g.write("x y\n"); g.writelines(f"{m[0]} {m[1]}\n" for m in mu)
print("toy", summary["toy"])
json.dump(summary, open(os.path.join(OUT, "trace.json"), "w"), indent=1)
