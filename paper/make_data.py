"""Every number and plotted point of the OPE-means report, generated from the raw per-run files.

Sources (all in results/):
  final_ope/official_*.json   the authors' own code (commit d820666), paper seeds, 4 threads, one session
  final_ope/ope_*.jsonl       OPE-means v3 in that same session
  final_ope_v4/, final_ope_v5/  OPE-means v4 and v5 on the paper seeds (v5 is the reported method)
  dev/ope_iter*.jsonl         development runs on dev seeds (ablations, hit rates, heavy search)
Writes paper/macros.tex and paper/data/*.dat.
"""
import glob, json, os
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results"); OUT = os.path.join(ROOT, "paper", "data")
os.makedirs(OUT, exist_ok=True)
PAPER = ["SHUTTLE", "SKIN-5", "SKIN-10", "KDDFULL", "SUSY-5", "SUSY-10"]
HELD = ["COVTYPE-5", "COVTYPE-10", "DEEP-5", "DEEP-10"]
ALL = PAPER + HELD
TAG = {d: d.replace("-", "").replace("5", "Five").replace("10", "Ten").replace("0", "") for d in ALL}
TAG.update({"SKIN-5": "SkinFive", "SKIN-10": "SkinTen", "SUSY-5": "SusyFive", "SUSY-10": "SusyTen",
            "COVTYPE-5": "CovFive", "COVTYPE-10": "CovTen", "DEEP-5": "DeepFive", "DEEP-10": "DeepTen",
            "SHUTTLE": "Shuttle", "KDDFULL": "Kdd"})
NICE = {"OKMeans": "OKMeans", "OKMeans2": "OKMeans2", "OKMeansFAISS": "OKMeans (FAISS)",
        "OKMeans2FAISS": "OKMeans2 (FAISS)", "TIKMeans": "TIKMeans", "KMeans++": "k-means++"}
macros = []


def M(name, val, fmt="{:.2f}"):
    macros.append("\\newcommand{\\%s}{%s}" % (name, fmt.format(val) if not isinstance(val, str) else val))


def jl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


# ---------------------------------------------------------------- final runs
ope = defaultdict(dict)                       # version -> dataset -> seed -> record
for ver, d in [("v3", "final_ope"), ("v4", "final_ope_v4"), ("v5", "final_ope_v5")]:
    for f in glob.glob(os.path.join(RES, d, "ope_*.jsonl")):
        for r in jl(f):
            ope[ver].setdefault(r["dataset"], {})[r["seed"]] = r
base = defaultdict(dict)                      # (dataset, algorithm) -> seed -> record
status = defaultdict(set)
for f in glob.glob(os.path.join(RES, "final_ope", "official_*.json")):
    d = json.load(open(f)); rs = d["results"] if isinstance(d, dict) else d
    for r in rs:
        status[(r["dataset"], r["algorithm"])].add(r["status"])
        if r.get("status") == "completed":
            base[(r["dataset"], r["algorithm"])][r["seed"]] = r

V = ope["v5"]
wins_total = comps = 0
rows = []
for ds in ALL:
    o = V[ds]; seeds = sorted(o)
    oc = np.array([o[s]["cost"] for s in seeds]); ot = np.mean([o[s]["seconds"] for s in seeds])
    algs = sorted(a for (d, a) in base if d == ds)
    means = {a: np.mean([r["cost"] for r in base[(ds, a)].values()]) for a in algs}
    best = min(means, key=means.get)

    def paired(a):
        b = base[(ds, a)]; ss = sorted(set(b) & set(o))
        dd = np.array([100 * (1 - o[s]["cost"] / b[s]["cost"]) for s in ss])
        return dd.mean(), int((dd > 0).sum()), len(ss)
    for a in algs:
        _, w, n = paired(a); comps += 1; wins_total += int(w == n)
    rok, wok, nok = paired("OKMeans"); rbest, wb, nb = paired(best)
    t = TAG[ds]
    M(f"ope{t}Mean", oc.mean(), "{:.5g}"); M(f"ope{t}Best", oc.min(), "{:.5g}"); M(f"ope{t}Worst", oc.max(), "{:.5g}")
    M(f"ope{t}Time", ot, "{:.1f}"); M(f"ope{t}Fone", np.mean([o[s].get("f1", np.nan) for s in seeds]), "{:.3f}")
    M(f"ok{t}Mean", means["OKMeans"], "{:.5g}"); M(f"ok{t}Time", np.mean([r["time_s"] for r in base[(ds, "OKMeans")].values()]), "{:.1f}")
    M(f"okf{t}Time", np.mean([r["time_s"] for r in base[(ds, "OKMeansFAISS")].values()]), "{:.1f}")
    M(f"bf{t}Fone", max(np.mean([r["f1"] for r in base[(ds, a)].values()]) for a in algs), "{:.3f}")
    M(f"ok{t}Fone", np.mean([r["f1"] for r in base[(ds, "OKMeans")].values()]), "{:.3f}")
    M(f"red{t}Ok", rok, "{:.2f}"); M(f"red{t}Best", rbest, "{:.2f}"); M(f"best{t}", NICE.get(best, best), "{}")
    M(f"bestMean{t}", means[best], "{:.5g}")
    allwin = all(paired(a)[1] == paired(a)[2] for a in algs)
    M(f"win{t}", f"{sum(paired(a)[1] for a in algs)}/{sum(paired(a)[2] for a in algs)}", "{}")
    tik = "TIKMeans" in algs
    rows.append(dict(ds=ds, held=ds in HELD, rok=rok, rbest=rbest, ope_t=ot,
                     okf_t=np.mean([r["time_s"] for r in base[(ds, "OKMeansFAISS")].values()]),
                     ok_t=np.mean([r["time_s"] for r in base[(ds, "OKMeans")].values()]),
                     ope_rel=[100 * (o[s]["cost"] / oc.mean() - 1) for s in seeds],
                     ok_rel=[100 * (base[(ds, "OKMeans")][s]["cost"] / oc.mean() - 1) for s in seeds],
                     allwin=allwin, tik=tik))
M("compsWon", wins_total, "{}"); M("compsTotal", comps, "{}")
M("redMaxOk", max(r["rok"] for r in rows), "{:.1f}")
M("redHeldMin", min(r["rok"] for r in rows if r["held"]), "{:.2f}"); M("redHeldMax", max(r["rok"] for r in rows if r["held"]), "{:.2f}")
M("speedKdd", rows[3]["okf_t"] / rows[3]["ope_t"], "{:.1f}")      # vs the fastest OKMeans variant (FAISS)
idx = {r["ds"]: i for i, r in enumerate(rows)}
with open(os.path.join(OUT, "bars.dat"), "w") as f:
    f.write("i ok best\n")
    for i, r in enumerate(rows):
        f.write(f"{i} {r['rok']:.4f} {r['rbest']:.4f}\n")
with open(os.path.join(OUT, "times.dat"), "w") as f:
    f.write("i ope okf ok\n")
    for i, r in enumerate(rows):
        f.write(f"{i} {r['ope_t']:.3f} {r['okf_t']:.3f} {r['ok_t']:.3f}\n")
STRIP = ["SHUTTLE", "SKIN-10", "KDDFULL", "SUSY-10", "DEEP-10"]
with open(os.path.join(OUT, "strip_ope.dat"), "w") as f, open(os.path.join(OUT, "strip_ok.dat"), "w") as g:
    f.write("y x\n"); g.write("y x\n")
    for j, ds in enumerate(STRIP):
        r = rows[idx[ds]]
        f.write("".join(f"{j} {min(v, 70):.4f}\n" for v in r["ope_rel"]))
        g.write("".join(f"{j + 0.32} {min(v, 70):.4f}\n" for v in r["ok_rel"]))
M("stripMaxOk", max(max(rows[idx[d]]["ok_rel"]) for d in STRIP), "{:.0f}")

# ---------------------------------------------------------------- versions on the paper seeds
VN = {"v3": "Three", "v4": "Four", "v5": "Five"}
for ver in ("v3", "v4", "v5"):
    for ds in ALL:
        b = min(min(r["cost"] for r in ope[v][ds].values()) for v in ("v3", "v4", "v5"))
        c = np.array([r["cost"] for r in ope[ver][ds].values()])
        M(f"hit{VN[ver]}{TAG[ds]}", int(np.sum(c <= b * (1 + 1e-4))), "{}")
        M(f"gap{VN[ver]}{TAG[ds]}", 100 * (c.max() / b - 1), "{:.3f}")

# ---------------------------------------------------------------- development history (dev seeds)
def dev(fname, variant):
    out = defaultdict(dict)
    for r in jl(os.path.join(RES, "dev", fname)):
        if r["variant"] == variant:
            out[r["dataset"]][r["seed"]] = r
    return out
v0 = dev("ope_iter4_dev_baseline.jsonl", "v0_f10_screen")
v1 = dev("ope_iter10_speed.jsonl", "v1_auto")
v1big = dev("ope_iter10_speed.jsonl", "v1_1start_s500k")
for ds in PAPER:
    if ds in v0:
        M(f"vzero{TAG[ds]}", np.mean([r["cost"] for r in v0[ds].values()]), "{:.5g}")
        M(f"vzeroSd{TAG[ds]}", np.std([r["cost"] for r in v0[ds].values()]), "{:.2g}")

# hit rates on dev seeds 1-20 for v3 / v4 / v5 and the move-family ablation
HIT_FILES = [("ope_iter17_seeding.jsonl", "v3_dsquared", "Three"), ("ope_iter23_levy_cost.jsonl", "levy3_ownrng", "Four"),
             ("ope_iter18_moves_colony.jsonl", "split_only", "Split"), ("ope_iter18_moves_colony.jsonl", "reseed_only", "Reseed"),
             ("ope_iter18_moves_colony.jsonl", "colony5", "Colony"), ("ope_iter17_seeding.jsonl", "v3_murmuration", "Murm"),
             ("ope_iter17_seeding.jsonl", "v3_compass", "Compass"), ("ope_iter19_quota.jsonl", "quota5", "Quota")]
alldev = defaultdict(list)
for f in glob.glob(os.path.join(RES, "dev", "ope_iter1[7-9]*.jsonl")) + glob.glob(os.path.join(RES, "dev", "ope_iter2[0-5]*.jsonl")):
    for r in jl(f):
        if 1 <= r["seed"] <= 20:
            alldev[r["dataset"]].append(r["cost"])
devbest = {d: min(v) for d, v in alldev.items()}
v5dev = defaultdict(dict)
for r in jl(os.path.join(RES, "dev", "ope_iter25_v5.jsonl")):
    v5dev[r["dataset"]][r["seed"]] = r
for ds in PAPER:      # v5 = v5 rows on large data, v5b rows on small data (identical to v4 there by construction)
    pass
for fname, var, tag in HIT_FILES + [("ope_iter25_v5.jsonl", "v5", "Five"), ("ope_iter25_v5.jsonl", "v5b", "FiveB")]:
    d = dev(fname, var)
    for ds in PAPER:
        if ds in d:
            c = np.array([r["cost"] for s, r in d[ds].items() if 1 <= s <= 20])
            M(f"dh{tag}{TAG[ds]}", int(np.sum(c <= devbest[ds] * (1 + 1e-5))), "{}")
            M(f"dt{tag}{TAG[ds]}", np.mean([r["seconds"] for s, r in d[ds].items() if 1 <= s <= 20]), "{:.1f}")
            M(f"dg{tag}{TAG[ds]}", 100 * (c.max() / devbest[ds] - 1), "{:.2f}")

# removing the whole local search (iteration 11; valid: unaffected by the move-type bug)
for fname in ("ope_iter11_ablation_small.jsonl", "ope_iter11_ablation_large.jsonl"):
    full = dev(fname, "v1"); nols = dev(fname, "no_local_search")
    for ds in nols:
        ref_runs = full.get(ds) or v1.get(ds) or v1big.get(ds)     # v1 on large data = 1 start, 500k sample
        ref = np.mean([r["cost"] for r in ref_runs.values()])
        M(f"noLs{TAG[ds]}", 100 * (np.mean([r["cost"] for r in nols[ds].values()]) / ref - 1), "{:.1f}")

# heavy search (iteration 14)
hv = dev("ope_iter14_heavy_search.jsonl", "heavy_search")
v2s1 = dev("ope_iter13_v2.jsonl", "ft10_top1")
gaps = []
for ds in PAPER:
    if ds in hv and ds in v2s1 and 1 in v2s1[ds]:
        g = 100 * (hv[ds][1]["cost"] / v2s1[ds][1]["cost"] - 1); gaps.append(abs(g))
        M(f"heavy{TAG[ds]}", g * 1e4, "{:+.2f}")             # in units of 1e-4 percent (ppm of cost * 1e2)
        M(f"heavyTime{TAG[ds]}", hv[ds][1]["seconds"], "{:.0f}")
M("heavyMaxPpm", max(gaps) * 1e4, "{:.0f}")

# outlier F1 per dataset (OPE v5 vs best F1 among baselines)
with open(os.path.join(OUT, "f1.dat"), "w") as f:
    f.write("i ope ok\n")
    for i, ds in enumerate(ALL):
        f.write(f"{i} {np.mean([r.get('f1', 0) for r in V[ds].values()]):.4f} "
                f"{np.mean([r['f1'] for r in base[(ds, 'OKMeans')].values()]):.4f}\n")

open(os.path.join(ROOT, "paper", "macros.tex"), "w").write("% generated by paper/make_data.py\n" + "\n".join(macros) + "\n")
print(f"wrote {len(macros)} macros; data files in {OUT}")


# ---------------------------------------------------------------- figure data: hit-rate heatmaps, ablation, trace
def hits_dev(fname, var, ds):
    d = dev(fname, var)
    if ds not in d:
        return None
    c = np.array([r["cost"] for s, r in d[ds].items() if 1 <= s <= 20])
    return int(np.sum(c <= devbest[ds] * (1 + 1e-5))), len(c)
VERS = [("v0", "ope_iter4_dev_baseline.jsonl", "v0_f10_screen"), ("v3", "ope_iter17_seeding.jsonl", "v3_dsquared"),
        ("v4", "ope_iter23_levy_cost.jsonl", "levy3_ownrng"), ("v5", "ope_iter25_v5.jsonl", "v5")]
with open(os.path.join(OUT, "heat_dev.dat"), "w") as f:
    f.write("x y v\n")
    for j, ds in enumerate(PAPER):
        for i, (_, fn, var) in enumerate(VERS[1:]):
            h = hits_dev(fn, var, ds) if not (var == "v5" and ds in ("SHUTTLE", "SKIN-5", "SKIN-10")) else \
                hits_dev(fn, "v5b", ds) or hits_dev(fn, var, ds)
            f.write(f"{i} {j} {100 * h[0] / h[1]:.0f}\n")
        f.write("\n")
with open(os.path.join(OUT, "heat_paper.dat"), "w") as f:
    f.write("x y v\n")
    for j, ds in enumerate(ALL):
        b = min(min(r["cost"] for r in ope[v][ds].values()) for v in ("v3", "v4", "v5"))
        for i, ver in enumerate(("v3", "v4", "v5")):
            c = np.array([r["cost"] for r in ope[ver][ds].values()])
            f.write(f"{i} {j} {100 * np.mean(c <= b * (1 + 1e-4)):.0f}\n")
        f.write("\n")
tot = {}
for ver in ("v3", "v4", "v5"):
    t = 0
    for ds in ALL:
        b = min(min(r["cost"] for r in ope[v][ds].values()) for v in ("v3", "v4", "v5"))
        t += int(sum(r["cost"] <= b * (1 + 1e-4) for r in ope[ver][ds].values()))
    M(f"paperHits{VN[ver]}", t, "{}")
with open(os.path.join(OUT, "ablation.dat"), "w") as f:
    f.write("i both split reseed colony\n")
    for i, ds in enumerate(PAPER):
        row = [hits_dev("ope_iter17_seeding.jsonl", "v3_dsquared", ds)] + \
              [hits_dev("ope_iter18_moves_colony.jsonl", v, ds) for v in ("split_only", "reseed_only", "colony5")]
        f.write(f"{i} " + " ".join(f"{100 * h[0] / h[1]:.0f}" for h in row) + "\n")
tj = os.path.join(OUT, "trace.json")
if os.path.exists(tj):
    T = json.load(open(tj))
    for ds in ("SHUTTLE", "SKIN-10", "KDDFULL", "SUSY-10"):
        M(f"trMoves{TAG[ds]}", T[ds]["moves"] - (3 if ds in ("SHUTTLE", "SKIN-10") else 2), "{}")
        M(f"trLevy{TAG[ds]}", T[ds]["families"]["levy"], "{}")
        M(f"trSplit{TAG[ds]}", T[ds]["families"]["split"], "{}")
        M(f"trReseed{TAG[ds]}", T[ds]["families"]["reseed"], "{}")
        assert T[ds]["identical"]
    oc = np.array(T["toy"]["okm_costs"]); bad = oc > T["toy"]["ope"] * 1.01
    M("toyBad", int(bad.sum()), "{}"); M("toyN", len(oc), "{}")
    M("toyBadMin", oc[bad].min() / T["toy"]["ope"], "{:.1f}"); M("toyBadMax", oc[bad].max() / T["toy"]["ope"], "{:.1f}")
    M("toyGoodGap", 100 * (oc[~bad].max() / T["toy"]["ope"] - 1), "{:.3f}")
open(os.path.join(ROOT, "paper", "macros.tex"), "w").write("% generated by paper/make_data.py\n" + "\n".join(macros) + "\n")
print(f"wrote {len(macros)} macros (with figure data)")

# paired excess cost of every baseline run over OPE-means v5 on the same seed (teaser)
ALG = ["KMeans++", "OKMeans", "OKMeans2", "OKMeansFAISS", "OKMeans2FAISS", "TIKMeans"]
ex = []
with open(os.path.join(OUT, "excess.dat"), "w") as f:
    f.write("x y a\n")
    for j, ds in enumerate(ALL):
        for ai, a in enumerate(ALG):
            for s, r in sorted(base.get((ds, a), {}).items()):
                e = 100 * (r["cost"] / V[ds][s]["cost"] - 1); ex.append(e)
                f.write(f"{max(e, 1e-3):.5f} {j + (ai - 2.5) * 0.11:.3f} {ai}\n")
M("exN", len(ex), "{}"); M("exMin", min(ex), "{:.3f}"); M("exPos", sum(e > 0 for e in ex), "{}")
M("exMedian", float(np.median(ex)), "{:.1f}")
open(os.path.join(ROOT, "paper", "macros.tex"), "w").write("% generated by paper/make_data.py\n" + "\n".join(macros) + "\n")


# ---------------------------------------------------------------- LaTeX tables
def sci(v):
    e = int(np.floor(np.log10(abs(v)))); return f"{v / 10 ** e:.4f}e{e}"
def sci_tex(v):
    e = int(np.floor(np.log10(abs(v)))); return f"${v / 10 ** e:.4f}\\,{{\\scriptstyle\\times10^{{{e}}}}}$"
rows_t = []; worst_vs_best = []
for ds in ALL:
    cells = []
    o = V[ds]; oc = np.array([r["cost"] for r in o.values()])
    for a in ALG:
        rs = base.get((ds, a))
        cells.append(sci_tex(np.mean([r["cost"] for r in rs.values()])) if rs else "{\\scriptsize OOM}")
    bmin = min(r["cost"] for a in ALG for r in base.get((ds, a), {}).values())
    worst_vs_best.append(100 * (oc.max() / bmin - 1))
    name = ds + ("$^\\dagger$" if ds in HELD else "")
    rows_t.append(f"{name} & " + " & ".join(cells) + f" & {{\\boldmath{sci_tex(oc.mean())}}} & "
                  f"{100 * (oc.max() / bmin - 1):+.3f}\\% \\\\")
    if ds == "SUSY-10":
        rows_t.append("\\midrule")
open(os.path.join(OUT, "main_table.tex"), "w").write("\n".join(rows_t) + "\n")
M("worstVsBestMax", max(worst_vs_best), "{:+.3f}"); M("worstBeatsAll", sum(w < 0 for w in worst_vs_best), "{}")
# F1 and time table
rows_f = []
for i, ds in enumerate(ALL):
    algs = [a for a in ALG if (ds, a) in base]
    f1s = {a: np.mean([r["f1"] for r in base[(ds, a)].values()]) for a in algs}
    ts = {a: np.mean([r["time_s"] for r in base[(ds, a)].values()]) for a in algs if a != "KMeans++"}
    fa = min(ts, key=ts.get); bf = max(f1s, key=f1s.get)
    of = np.mean([r["f1"] for r in V[ds].values()]); ot = np.mean([r["seconds"] for r in V[ds].values()])
    name = ds + ("$^\\dagger$" if ds in HELD else "")
    rows_f.append(f"{name} & {of:.3f} & {f1s[bf]:.3f} {{\\scriptsize({NICE[bf]})}} & {ot:.1f} & {ts[fa]:.1f} {{\\scriptsize({NICE[fa]})}} & "
                  f"{np.mean([r['time_s'] for r in base[(ds, 'KMeans++')].values()]):.1f} \\\\")
open(os.path.join(OUT, "f1_time_table.tex"), "w").write("\n".join(rows_f) + "\n")
open(os.path.join(ROOT, "paper", "macros.tex"), "w").write("% generated by paper/make_data.py\n" + "\n".join(macros) + "\n")
