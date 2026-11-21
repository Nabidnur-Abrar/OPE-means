"""Summary of the ARIES #2 final run (results/final_ope/): OPE-means vs the authors' own code, same session,
same machine, 4 threads, the paper's 10 seeds. Prints a markdown table per dataset and the paired comparison
(same seed) of OPE-means against each baseline. Usage: python benchmarks/summarize_final.py [DATASET ...]
"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "final_ope")
ORDER = ["SHUTTLE", "SKIN-5", "SKIN-10", "KDDFULL", "SUSY-5", "SUSY-10", "COVTYPE-5", "COVTYPE-10", "DEEP-5", "DEEP-10"]


def load():
    runs = defaultdict(dict)                     # (dataset, method) -> seed -> (cost, seconds, f1)
    status = defaultdict(set)
    for f in glob.glob(os.path.join(R, "ope_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            runs[(r["dataset"], "OPE-means")][r["seed"]] = (r["cost"], r["seconds"], r.get("f1"))
    for f in glob.glob(os.path.join(R, "official_*.json")):
        d = json.load(open(f)); rs = d["results"] if isinstance(d, dict) else d
        for r in rs:
            status[(r["dataset"], r["algorithm"])].add(r["status"])
            if r.get("status") == "completed":
                runs[(r["dataset"], r["algorithm"])][r["seed"]] = (r["cost"], r["time_s"], r.get("f1"))
    return runs, status


def main(datasets):
    runs, status = load()
    for ds in datasets:
        methods = sorted({m for (d, m) in runs if d == ds} | {m for (d, m) in status if d == ds},
                         key=lambda m: (m != "OPE-means", m))
        if not methods:
            continue
        print(f"\n### {ds}\n\n| method | best | mean ± sd | worst | mean time | outlier F1 | vs OPE-means (paired) |")
        print("|---|---|---|---|---|---|---|")
        ope = runs.get((ds, "OPE-means"), {})
        for m in methods:
            v = runs.get((ds, m), {})
            if not v:
                print(f"| {m} | {', '.join(sorted(status[(ds, m)]))} | | | | | |"); continue
            c = np.array([x[0] for x in v.values()]); t = np.array([x[1] for x in v.values()])
            f1 = [x[2] for x in v.values() if x[2] is not None]
            pair = ""
            if m != "OPE-means" and ope:
                s = sorted(set(v) & set(ope))
                dlt = np.array([100 * (ope[q][0] / v[q][0] - 1) for q in s])
                pair = f"OPE {dlt.mean():+.2f}% (better on {int((dlt < -1e-9).sum())}/{len(s)})"
            print(f"| {m} | {c.min():.5e} | {c.mean():.5e} ± {c.std():.1e} | {c.max():.5e} | {t.mean():.2f} s | "
                  f"{np.mean(f1):.3f} | {pair} |" if f1 else
                  f"| {m} | {c.min():.5e} | {c.mean():.5e} ± {c.std():.1e} | {c.max():.5e} | {t.mean():.2f} s | | {pair} |")


if __name__ == "__main__":
    main(sys.argv[1:] or ORDER)
