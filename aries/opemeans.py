"""OPE-means: robust (trimmed) k-means = e-means EMA passes (o-means statistic) + full-data
trimmed Lloyd + principal-axis split-merge local search with closed-form gains.

Objective (robust k-means, Charikar et al.; the benchmark of arXiv:2605.07130): choose k centres
and z outliers to minimise the sum of squared distances of the other n - z points.

Stages
1. Trimmed D^2 seeding on a uniform sample: greedy k-means++ where each point's D^2 weight is
   capped at the (1 - 2 z/n) quantile, so far-away outliers are not favoured as seeds.
2. o-means passes: mini-batch EMA (e-means style sum/count statistics with a cosine step) in
   which each batch drops its z/n farthest rows before the update.
3. Trimmed Lloyd on all rows (k-means--): assign, drop the z farthest, recompute means.
4. PE split-merge: for each cluster, deletion cost D_j = sum over its rows of (d2 - d1) and
   split gain G_j = (2/pi) N_j lambda_1(j) (exact top eigenvalue of its trimmed covariance).
   Propose: delete argmin D, split argmax G at c +/- sqrt(2/pi) sigma_1 u_1, run trimmed
   Lloyd; accept only if the robust cost decreases. Repeat until no proposal is accepted.
"""
import math
import time
import numpy as np
import faiss


def nearest(X, C, kk=1):
    D, I = faiss.knn(np.ascontiguousarray(X, dtype="float32"), np.ascontiguousarray(C, dtype="float32"), kk)
    return D, I


def segment_sums(X, labels, k, mask=None):
    """Per-cluster sums and counts via a sparse one-hot product (much faster than np.add.at)."""
    from scipy.sparse import csr_matrix
    if mask is not None:
        X, labels = X[mask], labels[mask]
    n = len(labels)
    oh = csr_matrix((np.ones(n, dtype=np.float64), (labels, np.arange(n))), shape=(k, n))
    return np.asarray(oh @ X, dtype=np.float64), np.bincount(labels, minlength=k)


def robust_cost(X, C, z, chunk=1 << 20):
    d = np.concatenate([nearest(X[s:s + chunk], C)[0][:, 0].astype(np.float64)
                        for s in range(0, len(X), chunk)])
    if z > 0:
        d = np.partition(d, len(d) - z)[:len(d) - z]
    return float(d.sum())


def trimmed_dsquared_seed(S, k, z_frac, rng, trials=None):
    """Greedy k-means++ with D^2 weights capped at the (1 - 2 z_frac) quantile."""
    n = len(S); trials = trials or (2 + int(math.log(k)))
    C = [S[rng.integers(n)]]
    best = ((S - C[0]) ** 2).sum(1)
    for _ in range(1, k):
        cap = np.quantile(best, 1 - min(0.5, 2 * z_frac)) if z_frac > 0 else np.inf
        w = np.minimum(best, cap)
        p = w / w.sum()
        cand = rng.choice(n, size=trials, p=p)
        scores = []
        for c in cand:
            nb = np.minimum(best, ((S - S[c]) ** 2).sum(1))
            scores.append(np.minimum(nb, cap).sum())
        c = cand[int(np.argmin(scores))]
        C.append(S[c]); best = np.minimum(best, ((S - S[c]) ** 2).sum(1))
    return np.array(C)


def omeans_passes(X, C, z_frac, rng, passes=1, batch=65536, alpha0=0.5):
    k, d = C.shape
    N = np.full(k, 1e-12); S = C * N[:, None]
    steps = passes * math.ceil(len(X) / batch); t = 0
    for _ in range(passes):
        perm = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            xb = X[perm[s:s + batch]]
            D, I = nearest(xb, C); D, I = D[:, 0], I[:, 0]
            keep = D <= np.quantile(D, 1 - z_frac) if z_frac > 0 else np.ones(len(D), bool)
            a = alpha0 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t / steps)))
            sums, cnt = segment_sums(xb, I, k, keep); cnt = cnt.astype(np.float64)
            N = (1 - a) * N + a * cnt; S = (1 - a) * S + a * sums
            ok = N > 1e-9; C = C.copy(); C[ok] = S[ok] / N[ok, None]
            t += 1
    return C


LLOYD_FIXED = False   # True: the convergence test below also works on the first iteration (see iteration 9)


def trimmed_lloyd(X, C, z, iters=30, tol=1e-7):
    """NOTE (iteration 9): with prev = inf, `prev - cost <= tol * prev` is inf <= inf, True, so before the fix this
    loop stopped after one update whatever `iters` said. Every run up to iteration 8 used one-update Lloyd."""
    k, d = C.shape
    prev = np.inf
    for _ in range(iters):
        D, I = nearest(X, C); D, I = D[:, 0].astype(np.float64), I[:, 0]
        if z > 0:
            thr = np.partition(D, len(D) - z)[len(D) - z - 1]
            keep = D <= thr
        else:
            keep = np.ones(len(D), bool)
        cost = D[keep].sum()
        sums, cnt = segment_sums(X, I, k, keep)
        ok = cnt > 0; C = C.copy(); C[ok] = sums[ok] / cnt[ok, None]
        if (np.isfinite(prev) or not LLOYD_FIXED) and prev - cost <= tol * prev:
            break
        prev = cost
    return C, robust_cost(X, C, z)


def split_merge(X, C, z, max_moves=10, lloyd_iters=15, proposals=1, force=False, screen=None):
    """screen: optional (S, zs) sample; proposals are ranked by trimmed-Lloyd cost on S and only
    the best one is run on the full data (accepted only if the full robust cost decreases)."""
    cost = robust_cost(X, C, z); k = len(C)
    moves = 0
    for _ in range(max_moves):
        D, I = nearest(X, C, 2)
        d1, d2, lab = D[:, 0].astype(np.float64), D[:, 1].astype(np.float64), I[:, 0]
        keep = d1 <= (np.partition(d1, len(d1) - z)[len(d1) - z - 1] if z > 0 else np.inf)
        delc = np.bincount(lab[keep], weights=(d2 - d1)[keep], minlength=k)
        gain = np.zeros(k); axes = np.zeros_like(C); sig = np.zeros(k)
        for j in range(k):
            Xj = X[keep & (lab == j)]
            if len(Xj) < 3:
                continue
            w, V = np.linalg.eigh(np.cov(Xj.T))
            gain[j] = (2 / math.pi) * len(Xj) * w[-1]; axes[j] = V[:, -1]; sig[j] = math.sqrt(max(w[-1], 0))
        # candidate (split src, delete tgt) pairs ranked by predicted net gain G_src - D_tgt
        pairs = sorted(((gain[s] - delc[t], s, t) for s in range(k) for t in range(k) if s != t),
                       reverse=True)[:proposals]
        accepted = False
        cands = []
        for net, src, tgt in pairs:
            if net <= 0 and not force:
                break
            C2 = C.copy()
            off = math.sqrt(2 / math.pi) * sig[src] * axes[src]
            C2[tgt] = C[src] - off; C2[src] = C[src] + off
            cands.append(C2)
        if screen is not None and len(cands) > 1:
            Ss, zs = screen
            scored = sorted((trimmed_lloyd(Ss, c2, zs, iters=lloyd_iters)[1], i) for i, c2 in enumerate(cands))
            cands = [cands[scored[0][1]]]
        for C2 in cands:
            C2, c2 = trimmed_lloyd(X, C2, z, iters=lloyd_iters)
            if c2 < cost * (1 - 1e-9):
                C, cost = C2, c2; moves += 1; accepted = True
                break
        if not accepted:
            break
    return C, cost, moves


def _axes(X, C, z):
    """Top principal axis and its standard deviation for every cluster of a trimmed assignment."""
    k = len(C)
    D, I = nearest(X, C); d, lab = D[:, 0].astype(np.float64), I[:, 0]
    keep = d <= (np.partition(d, len(d) - z)[len(d) - z - 1] if z > 0 else np.inf)
    axes = np.zeros_like(C, dtype=np.float64); sig = np.zeros(k); hm = np.zeros((k, 2))
    for j in range(k):
        Xj = X[keep & (lab == j)]
        if len(Xj) >= 3:
            w, V = np.linalg.eigh(np.cov(Xj.T.astype(np.float64)))
            axes[j] = V[:, -1]; sig[j] = math.sqrt(max(w[-1], 0.0))
            pj = (Xj.astype(np.float64) - C[j]) @ axes[j]          # projections on the top axis
            pos, neg = pj[pj > 0], pj[pj <= 0]
            hm[j] = (pos.mean() if len(pos) else sig[j], neg.mean() if len(neg) else -sig[j])
    return axes, sig, d, keep, hm


try:
    from numba import njit, prange
except ImportError:                       # pragma: no cover - plain-Python fallback
    njit = lambda *a, **k: (lambda f: f); prange = range


@njit(parallel=True, cache=True)
def _one_shot_kernel(S, I3, V3, newC, chidx, nch):
    """Per candidate and row: squared distance to the nearest centre after the move (the nearest unchanged
    centre is the first of the row's three nearest that the move does not touch)."""
    nc, n, d, m = newC.shape[0], S.shape[0], S.shape[1], I3.shape[1]
    out = np.empty((nc, n))
    for c in prange(nc):
        for i in range(n):
            best = np.inf
            for j in range(m):
                idx = I3[i, j]
                if idx != chidx[c, 0] and (nch[c] < 2 or idx != chidx[c, 1]):
                    best = V3[i, j]
                    break
            for q in range(nch[c]):
                s = 0.0
                for t in range(d):
                    diff = S[i, t] - newC[c, q, t]
                    s += diff * diff
                if s < best:
                    best = s
            out[c, i] = best if best > 0.0 else 0.0
    return out


@njit(parallel=True, cache=True)
def _assign_kernel(X, C):
    """Nearest centre and squared distance for every row (float64 accumulation); k is small here."""
    n, d = X.shape; k = C.shape[0]
    lab = np.empty(n, np.int64); dist = np.empty(n)
    for i in prange(n):
        best = np.inf; bj = 0
        for j in range(k):
            s = 0.0
            for t in range(d):
                diff = X[i, t] - C[j, t]
                s += diff * diff
            if s < best:
                best = s; bj = j
        lab[i] = bj; dist[i] = best
    return lab, dist


@njit(cache=True)
def _sums_kernel(X, lab, keep, k):
    n, d = X.shape
    sums = np.zeros((k, d)); cnt = np.zeros(k)
    for i in range(n):
        if keep[i]:
            j = lab[i]; cnt[j] += 1.0
            for t in range(d):
                sums[j, t] += X[i, t]
    return sums, cnt


@njit(parallel=True, cache=True)
def _hamerly_assign(X, C, s, lab, low, full):
    """One exact assignment step with Hamerly bounds. For every row it computes the exact distance to its current
    centre (needed anyway for trimming); only when that distance exceeds max(s[a], low) -- half the distance from
    the centre to its nearest other centre, and a lower bound on the distance to the second-nearest centre -- are
    all k distances computed. Returns squared distances to the assigned centres and the number of full scans."""
    n, d = X.shape; k = C.shape[0]
    dist = np.empty(n); nfull = np.zeros(n, np.int64)
    for i in prange(n):
        a = lab[i]
        own = 0.0
        if not full:
            for t in range(d):
                diff = X[i, t] - C[a, t]
                own += diff * diff
            r = np.sqrt(own)
            bound = s[a] if s[a] > low[i] else low[i]
            if r <= bound:
                dist[i] = own
                continue
        b1 = np.inf; b2 = np.inf; j1 = 0
        for j in range(k):
            q = 0.0
            for t in range(d):
                diff = X[i, t] - C[j, t]
                q += diff * diff
            if q < b1:
                b2 = b1; b1 = q; j1 = j
            elif q < b2:
                b2 = q
        lab[i] = j1; dist[i] = b1; low[i] = np.sqrt(b2); nfull[i] = 1
    return dist, nfull.sum()


def trimmed_lloyd_hamerly(X, C, z, iters=30, tol=1e-7, stats=None):
    """Same iterates as trimmed_lloyd_fast (up to exact distance ties), with Hamerly's triangle-inequality bounds:
    a row whose own-centre distance is within its bound keeps its centre without scanning the other k-1."""
    C = np.ascontiguousarray(C, dtype=np.float64); k = len(C); n = len(X)
    lab = np.zeros(n, np.int64); low = np.zeros(n)
    prev = np.inf; full = True; scans = 0
    for it in range(iters + 1):
        cc = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(2)); np.fill_diagonal(cc, np.inf)
        s = 0.5 * cc.min(1) if k > 1 else np.full(k, np.inf)
        dist, nf = _hamerly_assign(X, C, s, lab, low, full); full = False; scans += nf
        if z > 0:
            part = np.partition(dist, n - z - 1)
            thr = part[n - z - 1]; keep = dist <= thr; cost = float(part[:n - z].sum())
        else:
            keep = np.ones(n, np.bool_); cost = float(dist.sum())
        if it == iters or (np.isfinite(prev) and prev - cost <= tol * prev):
            break
        prev = cost
        sums, cnt = _sums_kernel(X, lab, keep, k)
        ok = cnt > 0; Cn = C.copy(); Cn[ok] = sums[ok] / cnt[ok, None]
        move = np.sqrt(((Cn - C) ** 2).sum(1))
        # the second-nearest distance can drop by at most the largest move of any centre other than the own one
        order = np.argsort(move)[::-1]; m1 = move[order[0]]; m2 = move[order[1]] if k > 1 else 0.0
        low -= np.where(lab == order[0], m2, m1)
        C = Cn
    if stats is not None:
        stats["full_scans"] = int(scans); stats["iterations"] = it + 1; stats["rows"] = n
    return C.astype(np.float32), cost


def trimmed_lloyd_fast(X, C, z, iters=30, tol=1e-7):
    """Trimmed Lloyd with fused Numba kernels. Every assignment pass yields the exact robust cost of the current
    centres, so the loop stops on convergence and returns those centres with that cost (no extra pass)."""
    C = np.ascontiguousarray(C, dtype=np.float64); k = len(C); n = len(X)
    prev = np.inf
    for it in range(iters + 1):
        lab, dist = _assign_kernel(X, C)
        if z > 0:
            part = np.partition(dist, n - z - 1)
            thr = part[n - z - 1]; keep = dist <= thr; cost = float(part[:n - z].sum())
        else:
            keep = np.ones(n, np.bool_); cost = float(dist.sum())
        if it == iters or (np.isfinite(prev) and prev - cost <= tol * prev):
            return C.astype(np.float32), cost
        prev = cost
        sums, cnt = _sums_kernel(X, lab, keep, k)
        ok = cnt > 0; C = C.copy(); C[ok] = sums[ok] / cnt[ok, None]
    return C.astype(np.float32), cost


def _one_shot_costs(Ss, C, zss, cands, changed):
    """Exact robust cost of each candidate centre set on Ss, before any Lloyd step. A candidate differs from C
    only in the rows listed in `changed[i]`, so only those distance columns are recomputed."""
    Ss64 = Ss.astype(np.float64)
    sq = (Ss64 ** 2).sum(1)
    Dall = sq[:, None] - 2 * Ss64 @ C.T.astype(np.float64) + (C.astype(np.float64) ** 2).sum(1)[None, :]
    out = []
    n = len(Ss); k = Dall.shape[1]
    # three nearest centres per row: the nearest centre outside a changed set of <= 2 is among them
    m = min(3, k)
    I3 = np.argpartition(Dall, m - 1, axis=1)[:, :m] if k > m else np.tile(np.arange(k), (n, 1))
    V3 = np.take_along_axis(Dall, I3, 1); o = np.argsort(V3, 1)
    I3 = np.take_along_axis(I3, o, 1); V3 = np.take_along_axis(V3, o, 1)
    nc = len(cands)
    chidx = np.full((nc, 2), -1, np.int64); nch = np.zeros(nc, np.int64)
    newC = np.zeros((nc, 2, Ss.shape[1]), np.float64)
    for c, (C2, ch) in enumerate(zip(cands, changed)):
        nch[c] = len(ch); chidx[c, :len(ch)] = ch; newC[c, :len(ch)] = C2[ch]
    d = _one_shot_kernel(Ss64, I3.astype(np.int64), V3, newC, chidx, nch)
    if zss > 0:
        d = np.partition(d, n - zss, axis=1)[:, :n - zss]
    return list(d.sum(1))


def local_search(S, C, zs, rng, screen_n=50_000, swap_iters=3, top=3, refine_iters=20, add_samples=3,
                 max_moves=50, eps=1e-6, fast_top=None, split="gauss", fast=False, moves="both", pool=None,
                 quota=None, levy=0, levy_draws=3, levy_splits=0, levy_seed=12345, trace=None):
    """trace: optional list; each accepted move appends (family, sample cost, seconds since start, centres), family in
    'start' / 'split' / 'reseed' / 'pool' / 'levy'. Diagnostics only; results are unchanged.
    fast_top: if set, every candidate is first scored by its exact one-shot robust cost on the screening
    subsample (no Lloyd step), and only the best `fast_top` get `swap_iters` trimmed-Lloyd steps."""
    """Exhaustive single-swap local search on a sample (k is small on this benchmark).

    Every round proposes all k(k-1) moves 'split cluster s along its principal axis, delete cluster t', plus
    k * add_samples moves 'delete t, re-seed it at a point drawn by trimmed D^2', scores each by a few trimmed
    Lloyd steps on a screening subsample, refines the best `top` on the whole sample, and accepts the best one
    only if it lowers the sample's robust cost. Stops at a local optimum (no accepted move)."""
    lloyd = {"tidal": trimmed_lloyd_tidal, "hamerly": trimmed_lloyd_hamerly}.get(fast) or \
        (trimmed_lloyd_fast if fast else trimmed_lloyd)
    k = len(C); n = len(S)
    Ss = S[:min(screen_n, n)]; zss = int(round(zs * len(Ss) / n))
    zf = zs / n
    C, cost = lloyd(S, C, zs, iters=refine_iters)
    _t0 = time.time()
    if trace is not None:
        trace.append(("start", float(cost), 0.0, C.copy()))
    n_moves = 0          # (before iteration 18 this counter was also called `moves`, shadowing the setting)
    n_levy = 0; n_levy_ok = LEVY_STATS
    for _ in range(max_moves):
        axes, sig, d, keep, hm = _axes(Ss, C, zss)
        cap = np.quantile(d, 1 - min(0.5, 2 * zf)) if zf > 0 else np.inf
        w = np.minimum(d, cap); p = w / w.sum()
        cands, changed, fam = [], [], []
        for t in range(k):
            for s in range(k):
                if moves != "reseed" and s != t and sig[s] > 0:
                    if split in ("halfmeans", "both"):  # exact half-means of the cut through c along u_1
                        C2 = C.copy(); C2[t] = C[s] + hm[s, 1] * axes[s]; C2[s] = C[s] + hm[s, 0] * axes[s]
                        cands.append(C2); changed.append([s, t]); fam.append(0)
                    if split in ("gauss", "both"):      # Gaussian half-means c +- sqrt(2/pi) sigma_1 u_1
                        off = math.sqrt(2 / math.pi) * sig[s] * axes[s]
                        C2 = C.copy(); C2[t] = C[s] - off; C2[s] = C[s] + off
                        cands.append(C2); changed.append([s, t]); fam.append(0)
            for i in (rng.choice(len(Ss), size=add_samples, p=p) if moves != "split" else []):
                C2 = C.copy(); C2[t] = Ss[i]; cands.append(C2); changed.append([t]); fam.append(1)
            if pool is not None:                       # pheromone trails: centres the ants' local optima share
                for c in pool:
                    C2 = C.copy(); C2[t] = c; cands.append(C2); changed.append([t]); fam.append(2)
        idx = range(len(cands))
        if fast_top is not None:
            one = _one_shot_costs(Ss, C, zss, cands, changed)
            if quota:      # per-family quota: no move family can crowd the others out of the funnel
                idx = [i for f_ in sorted(set(fam)) for i in
                       sorted((i for i in range(len(cands)) if fam[i] == f_), key=lambda i: one[i])[:quota]]
            else:
                idx = sorted(idx, key=lambda i: one[i])[:fast_top]
        scored = sorted(((lloyd(Ss, cands[i], zss, iters=swap_iters)[1], i) for i in idx))
        best = None
        for _, i in scored[:top]:
            C2, c2 = lloyd(S, cands[i], zs, iters=refine_iters)
            if best is None or c2 < best[1]:
                best = (C2, c2, i)
        if best[1] < cost * (1 - eps):
            C, cost = best[0], best[1]; n_moves += 1
            if trace is not None:
                trace.append((("split", "reseed", "pool")[fam[best[2]]], float(cost), time.time() - _t0, C.copy()))
            continue
        if n_levy < levy:
            # Levy flight (iteration 21): no single move helps, so try jumps that move TWO centres at once
            # (multi-swap local search, Kanungo et al. 2004). Every pair of centres, each re-placed at a trimmed-D^2
            # draw; all scored exactly by the eclipse kernel (it handles two changed centres), best few refined.
            n_levy += 1
            lrng = np.random.default_rng(levy_seed + n_levy)  # own stream: a failed flight changes nothing else
            lc, lch = [], []
            for t1 in range(k):
                for t2 in range(t1 + 1, k):
                    for _ in range(levy_draws):
                        i1, i2 = lrng.choice(len(Ss), size=2, replace=False, p=p)
                        C2 = C.copy(); C2[t1] = Ss[i1]; C2[t2] = Ss[i2]; lc.append(C2); lch.append([t1, t2])
            if levy_splits and k >= 3:
                off = (math.sqrt(2 / math.pi) * sig)[:, None] * axes
                for _ in range(levy_splits):           # split + jump: split s into (s, t1), re-place t2
                    s_, t1, t2 = lrng.choice(k, size=3, replace=False)
                    i2 = lrng.choice(len(Ss), p=p)
                    C2 = C.copy(); C2[t1] = C[s_] - off[s_]; C2[s_] = C[s_] + off[s_]; C2[t2] = Ss[i2]
                    lc.append(C2); lch.append([int(s_), int(t1), int(t2)])
                if k >= 4:
                    for _ in range(levy_splits):       # double split: (s1 -> s1, t1) and (s2 -> s2, t2)
                        s1, s2, t1, t2 = lrng.choice(k, size=4, replace=False)
                        C2 = C.copy()
                        C2[t1] = C[s1] - off[s1]; C2[s1] = C[s1] + off[s1]
                        C2[t2] = C[s2] - off[s2]; C2[s2] = C[s2] + off[s2]
                        lc.append(C2); lch.append([int(s1), int(t1), int(s2), int(t2)])
            one = _one_shot_costs4(Ss, C, zss, lc, lch)
            li = sorted(range(len(lc)), key=lambda q: one[q])[:fast_top or 10]
            sc = sorted((lloyd(Ss, lc[q], zss, iters=swap_iters)[1], q) for q in li)
            C2, c2 = lloyd(S, lc[sc[0][1]], zs, iters=refine_iters)
            if c2 < cost * (1 - eps):
                C, cost = C2, c2; n_moves += 1; n_levy_ok[0] += 1
                if trace is not None:
                    trace.append(("levy", float(cost), time.time() - _t0, C.copy()))
                continue
        break
    return C, cost, n_moves


def _check_input(X, k, z):
    if X.ndim != 2:
        raise ValueError(f"X must have shape (n, d), got {X.shape}")
    for name, value in (("k", k), ("z", z)):
        if not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be a whole number, got {value}")
    if k < 1 or z < 0 or k + z > len(X):
        raise ValueError(f"need k >= 1, z >= 0 and k + z <= {len(X)} (the number of rows), got k={k}, z={z}")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN, infinity or a value too large for float32")


def ope_means(X, k, z, seed=0, sample=200_000, passes=1, lloyd_iters=30, max_moves=10, proposals=1,
              force=False, starts=1, screen=False, ls=None, select="sample", seed_n=None, constellation=None, seeding="dsquared", colony=0,
              colony_n=50_000, resample=False, large_starts=1):
    """ls: optional dict of local_search() options; when given, the sample stage runs the exhaustive
    sample local search from every start, keeps the best start, then trims-Lloyd on all rows."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    _check_input(X, k, z)
    if constellation is not None:
        return ope_constellation(X, k, z, seed=seed, **constellation)
    if ls is not None and "tidal_stop" in ls:
        global TIDAL_STOP_FRAC
        ls = dict(ls); TIDAL_STOP_FRAC = ls.pop("tidal_stop")
    if ls is not None:
        rng = np.random.default_rng(seed)
        X = np.ascontiguousarray(X, dtype=np.float32)
        zf = z / len(X)
        S = X[rng.choice(len(X), min(sample, len(X)), replace=False)]
        zs = int(round(zf * len(S)))
        flloyd = {"tidal": trimmed_lloyd_tidal, "hamerly": trimmed_lloyd_hamerly}.get(ls.get("fast")) or \
            (trimmed_lloyd_fast if ls.get("fast") else trimmed_lloyd)
        best = None; total_moves = 0; finals = []
        if starts == "auto":     # the sample is the whole dataset: starts are cheap; above that `large_starts`
            starts = 3 if len(X) <= sample else large_starts
        pool = None
        if colony:
            # Ant colony (iteration 18): `colony` quick ants, each a full local search on its own small subsample,
            # leave their centres in a shared pool; the main search may move any of its centres onto them.
            ants = []
            for _ in range(colony):
                Sa = S[rng.choice(len(S), min(colony_n, len(S)), replace=False)]
                za = int(round(zf * len(Sa)))
                Ca = trimmed_dsquared_seed(Sa[:seed_n].astype(np.float64) if seed_n else Sa.astype(np.float64),
                                           k, zf, rng).astype(np.float32)
                ants.append(local_search(Sa, Ca, za, rng, **ls)[0])
            pool = np.vstack(ants).astype(np.float32)
            ls = dict(ls, pool=pool)
        for st in range(starts):
            if resample and st > 0 and len(X) > sample:      # independent starts: each searches its own sample
                S = X[rng.choice(len(X), min(sample, len(X)), replace=False)]
            Sd = S[:seed_n] if seed_n else S                 # seeding on a subsample of the sample
            if seeding == "murmuration":
                C0 = murmuration_seed(Sd, k, zf, rng).astype(np.float32)
            elif seeding == "compass":
                C0 = compass_seed(Sd, k, zf, rng).astype(np.float32)
            else:
                C0 = trimmed_dsquared_seed(Sd.astype(np.float64), k, zf, rng).astype(np.float32)
            C0, c0, mv = local_search(S, C0, zs, rng, **ls); total_moves += mv
            finals.append((C0, c0))
            if best is None or c0 < best[1]:
                best = (C0, c0)
        if select == "full" and len(finals) > 1:
            # sample costs of competing local optima differ by less than the sample's own noise on large data:
            # finish every start on all rows and keep the lowest full-data robust cost
            done = [flloyd(X, c0, z, iters=lloyd_iters) for c0, _ in finals]
            C, cost = min(done, key=lambda t: t[1])
        else:
            C, cost = flloyd(X, best[0], z, iters=lloyd_iters)
        moves = 0
        if max_moves > 0:
            scr = (S, zs) if screen and len(S) < len(X) else None
            C, cost, moves = split_merge(X, C, z, max_moves=max_moves, proposals=proposals, force=force, screen=scr)
        return C.astype(np.float32), cost, dict(moves=moves, ls_moves=total_moves)
    return _ope_means_v0(X, k, z, seed, sample, passes, lloyd_iters, max_moves, proposals, force, starts, screen)


def _ope_means_v0(X, k, z, seed=0, sample=200_000, passes=1, lloyd_iters=30, max_moves=10, proposals=1,
                  force=False, starts=1, screen=False):
    """Returns centres, robust cost on X, and a dict of diagnostics."""
    rng = np.random.default_rng(seed)
    X = np.ascontiguousarray(X, dtype=np.float32)
    zf = z / len(X)
    S = X[rng.choice(len(X), min(sample, len(X)), replace=False)].astype(np.float64)
    zs = int(round(zf * len(S)))
    best = None
    for _ in range(starts):          # cheap multi-start: seed + a few trimmed Lloyd steps on the sample
        C0 = trimmed_dsquared_seed(S, k, zf, rng)
        C0, c0 = trimmed_lloyd(S.astype(np.float32), C0, zs, iters=5)
        if best is None or c0 < best[1]:
            best = (C0, c0)
    C = best[0]
    if passes > 0:
        C = omeans_passes(X, C, zf, rng, passes=passes)
    C, cost = trimmed_lloyd(X, C, z, iters=lloyd_iters)
    scr = (S.astype(np.float32), zs) if screen and len(S) < len(X) else None
    C, cost, moves = split_merge(X, C, z, max_moves=max_moves, proposals=proposals, force=force, screen=scr)
    return C.astype(np.float32), cost, dict(moves=moves)


# OPE-means v1 (iteration 10): exhaustive sample local search with exact one-shot scoring, converging fused trimmed
# Lloyd, 500k-row sample, 3 starts when the data fit in the sample (else 1), starts chosen by full-data cost.
OPE_V1 = dict(ls=dict(fast_top=10, fast=True), starts="auto", max_moves=0, sample=500_000, seed_n=50_000,
              select="full")

# OPE-means v2 (iteration 13): v1 with exact Hamerly-accelerated trimmed Lloyd, both move families (until iteration 18
# the `moves` setting was shadowed and had no effect, so every run used both), the 10 best candidates by exact one-shot cost get 3
# trimmed-Lloyd steps on the screening subsample and only the best one is refined on the sample.
OPE_V2 = dict(ls=dict(fast_top=10, fast="hamerly", top=1, moves="both"), starts="auto", max_moves=0,
              sample=500_000, seed_n=50_000, select="full")


# =================================================================================================================
# Constellations (iteration 15): a small weighted sketch of "stars" on which the local search navigates.
# Each star is drawn with probability q(x) = 1/2 * min(d(x), r)^2 / sum + 1/2 * 1/(k |P_a(x)|) -- the robust
# version of a k-means sensitivity bound (distances to a pilot solution, capped at the trimming radius r so that
# outliers cannot pose as bright stars) -- and carries weight w = 1 / (m q(x)), so that every candidate centre set
# sees an unbiased estimate of its full-data cost. Trimming on the sketch removes outlier *mass* z.
# =================================================================================================================

@njit(cache=True)
def _wsums_kernel(X, lab, keep, w, k):
    n, d = X.shape
    sums = np.zeros((k, d)); cnt = np.zeros(k)
    for i in range(n):
        if keep[i]:
            j = lab[i]; cnt[j] += w[i]
            for t in range(d):
                sums[j, t] += w[i] * X[i, t]
    return sums, cnt


def _wtrim(dist, w, zmass):
    """Keep the lightest-distance rows until the dropped weight reaches zmass; returns (keep mask, weighted cost)."""
    if zmass <= 0:
        return np.ones(len(dist), np.bool_), float((w * dist).sum())
    order = np.argsort(dist)
    cw = np.cumsum(w[order]); total = cw[-1]
    nkeep = int(np.searchsorted(cw, total - zmass, side="right"))
    keep = np.zeros(len(dist), np.bool_); keep[order[:nkeep]] = True
    return keep, float((w[order[:nkeep]] * dist[order[:nkeep]]).sum())


def wtrimmed_lloyd(S, w, C, zmass, iters=30, tol=1e-7):
    C = np.ascontiguousarray(C, dtype=np.float64); k = len(C); prev = np.inf
    for it in range(iters + 1):
        lab, dist = _assign_kernel(S, C)
        keep, cost = _wtrim(dist, w, zmass)
        if it == iters or (np.isfinite(prev) and prev - cost <= tol * prev):
            break
        prev = cost
        sums, cnt = _wsums_kernel(S, lab, keep, w, k)
        ok = cnt > 0; C = C.copy(); C[ok] = sums[ok] / cnt[ok, None]
    return C.astype(np.float32), cost


def constellation(X, k, z, rng, m=50_000, pilot_n=50_000):
    """The weighted sketch. A pilot solution (trimmed D^2 seeding + trimmed Lloyd on a uniform pilot sample) gives
    each row its distance; one exact pass over all rows."""
    n = len(X); zf = z / n
    P = X[rng.choice(n, min(pilot_n, n), replace=False)]
    C0 = trimmed_dsquared_seed(P.astype(np.float64), k, zf, rng).astype(np.float32)
    C0, _ = trimmed_lloyd_fast(P, C0, int(round(zf * len(P))), iters=10)
    lab, dist = _assign_kernel(X, C0.astype(np.float64))
    r = np.partition(dist, n - z - 1)[n - z - 1] if z > 0 else np.inf
    dc = np.minimum(dist, r)
    size = np.bincount(lab[dist <= r], minlength=k).astype(np.float64); size[size == 0] = 1.0
    q = 0.5 * dc / dc.sum() + 0.5 / (k * size[lab])
    q /= q.sum()
    idx = rng.choice(n, size=m, replace=True, p=q)
    return np.ascontiguousarray(X[idx]), 1.0 / (m * q[idx]), C0


def local_search_w(S, w, C, zmass, rng, screen=None, swap_iters=3, refine_iters=20, add_samples=3, max_moves=50,
                   fast_top=10, eps=1e-6):
    """Delete-and-reseed single-swap local search on a weighted sketch (as `local_search`, weighted)."""
    k = len(C); W = w.sum(); zf = zmass / W
    C, cost = wtrimmed_lloyd(S, w, C, zmass, iters=refine_iters)
    moves = 0
    for _ in range(max_moves):
        lab, d = _assign_kernel(S, C.astype(np.float64))
        cap = np.quantile(d, 1 - min(0.5, 2 * zf)) if zf > 0 else np.inf
        p = w * np.minimum(d, cap); p = p / p.sum()
        cands, changed = [], []
        for t in range(k):
            for i in rng.choice(len(S), size=add_samples, p=p):
                C2 = C.copy(); C2[t] = S[i]; cands.append(C2); changed.append([t])
        # exact one-shot weighted cost of every candidate
        Dall = ((S.astype(np.float64)[:, None, :] - C.astype(np.float64)[None]) ** 2).sum(2)
        m3 = min(3, k)
        I3 = np.argsort(Dall, 1)[:, :m3]; V3 = np.take_along_axis(Dall, I3, 1)
        nc = len(cands); chidx = np.full((nc, 2), -1, np.int64); nch = np.ones(nc, np.int64)
        newC = np.zeros((nc, 2, S.shape[1]))
        for c, (C2, ch) in enumerate(zip(cands, changed)):
            chidx[c, 0] = ch[0]; newC[c, 0] = C2[ch[0]]
        dd = _one_shot_kernel(S.astype(np.float64), I3.astype(np.int64), V3, newC, chidx, nch)
        one = [_wtrim(dd[c], w, zmass)[1] for c in range(nc)]
        idx = sorted(range(nc), key=lambda i: one[i])[:fast_top]
        scored = sorted((wtrimmed_lloyd(S, w, cands[i], zmass, iters=swap_iters)[1], i) for i in idx)
        C2, c2 = wtrimmed_lloyd(S, w, cands[scored[0][1]], zmass, iters=refine_iters)
        if c2 < cost * (1 - eps):
            C, cost = C2, c2; moves += 1
        else:
            break
    return C, cost, moves


def ope_constellation(X, k, z, seed=0, m=50_000, starts="auto", lloyd_iters=200, pilot_n=50_000):
    """OPE-means with Constellations: local search on a weighted m-star sketch instead of a uniform sample, then
    exact Hamerly trimmed Lloyd on all rows; starts compared by full-data cost."""
    rng = np.random.default_rng(seed)
    X = np.ascontiguousarray(X, dtype=np.float32)
    if starts == "auto":
        starts = 3 if len(X) <= 500_000 else 1
    finals = []; total = 0
    for _ in range(starts):
        S, w, C0 = constellation(X, k, z, rng, m=m, pilot_n=pilot_n)
        C, c, mv = local_search_w(S, w, C0, float(z), rng); total += mv
        finals.append(trimmed_lloyd_hamerly(X, C, z, iters=lloyd_iters))
    C, cost = min(finals, key=lambda t: t[1])
    return C, cost, dict(ls_moves=total)


# =================================================================================================================
# Tidal locking (iteration 16): exact trimmed Lloyd in which most points do no work.
# A point is *locked* when its bounds prove that (1) it keeps its centre (Hamerly: own-distance upper bound below
# max(s_a, lower bound to the other centres)) and (2) it stays on its side of the trimming radius ("event
# horizon"): the (n - z)-th smallest distance moves by at most the largest centre move D, so a point whose upper
# bound is below tau_prev - D is surely kept, one whose lower bound is above tau_prev + D surely trimmed. Locked
# points cost a few comparisons; only the others get exact distances. Cluster sums are updated incrementally,
# for points whose centre or kept/trimmed status changed. Iterates are those of trimmed Lloyd; the loop stops at the
# exact fixed point (no centre or status change), then one pass computes the exact cost.
# =================================================================================================================

@njit(parallel=True, cache=True)
def _tidal_pass(X, C, s, delta, m1, m2, amax, lab, r, lo, low, tau_lo, tau_hi, status, dex):
    n, d = X.shape; k = C.shape[0]
    work = np.zeros(n, np.int64)                     # 0 locked, 1 own distance computed, 2 full scan
    for i in prange(n):
        a = lab[i]
        r[i] += delta[a]
        lo[i] = lo[i] - delta[a] if lo[i] > delta[a] else 0.0
        low[i] -= m2 if a == amax else m1
        bound = s[a] if s[a] > low[i] else low[i]
        exact = False
        if r[i] > bound:
            q = 0.0
            for t in range(d):
                df = X[i, t] - C[a, t]; q += df * df
            r[i] = np.sqrt(q); lo[i] = r[i]; exact = True; work[i] = 1
            if r[i] > bound:
                b1 = np.inf; b2 = np.inf; j1 = 0
                for j in range(k):
                    q = 0.0
                    for t in range(d):
                        df = X[i, t] - C[j, t]; q += df * df
                    if q < b1:
                        b2 = b1; b1 = q; j1 = j
                    elif q < b2:
                        b2 = q
                lab[i] = j1; r[i] = np.sqrt(b1); lo[i] = r[i]; low[i] = np.sqrt(b2); work[i] = 2
        if r[i] < tau_lo:
            status[i] = 1                            # surely kept
        elif lo[i] > tau_hi:
            status[i] = 2                            # surely trimmed
        else:
            if not exact:
                q = 0.0
                a = lab[i]
                for t in range(d):
                    df = X[i, t] - C[a, t]; q += df * df
                r[i] = np.sqrt(q); lo[i] = r[i]; work[i] = 1
            dex[i] = r[i] * r[i]; status[i] = 3       # near the horizon: exact
    return work


@njit(cache=True)
def _tidal_update(X, lab_old, kept_old, lab, kept, sums, cnt):
    n, d = X.shape; changed = 0
    for i in range(n):
        if lab_old[i] != lab[i] or kept_old[i] != kept[i]:
            changed += 1
            if kept_old[i]:
                j = lab_old[i]; cnt[j] -= 1.0
                for t in range(d):
                    sums[j, t] -= X[i, t]
            if kept[i]:
                j = lab[i]; cnt[j] += 1.0
                for t in range(d):
                    sums[j, t] += X[i, t]
    return changed


@njit(parallel=True, cache=True)
def _own_dist(X, C, lab):
    n, d = X.shape; out = np.empty(n)
    for i in prange(n):
        a = lab[i]; q = 0.0
        for t in range(d):
            df = X[i, t] - C[a, t]; q += df * df
        out[i] = q
    return out


LEVY_STATS = [0]        # successful Levy flights since import (diagnostics)
TIDAL_STOP_FRAC = 0.0   # stop once at most this fraction of rows change centre or kept status (0 = fixed point)


def trimmed_lloyd_tidal(X, C, z, iters=200, tol=None, stats=None, resync=25, stop_frac=None):
    """Exact trimmed Lloyd with tidal locking (see above). `tol` is ignored: the loop stops when at most
    stop_frac * n rows changed centre or kept status in the last iteration (0: the exact fixed point)."""
    stop_frac = TIDAL_STOP_FRAC if stop_frac is None else stop_frac
    C = np.ascontiguousarray(C, dtype=np.float64); k = len(C); n = len(X)
    lab = np.zeros(n, np.int64); low = np.zeros(n)
    dist, _ = _hamerly_assign(X, C, np.zeros(k), lab, low, True)
    r = np.sqrt(dist); lo = r.copy()
    if z > 0:
        tau2 = np.partition(dist, n - z - 1)[n - z - 1]; kept = dist <= tau2
    else:
        tau2 = np.inf; kept = np.ones(n, np.bool_)
    sums, cnt = _sums_kernel(X, lab, kept, k)
    status = np.zeros(n, np.int64); dex = np.zeros(n)
    work_total = n * k; it = 0
    for it in range(1, iters + 1):
        ok = cnt > 0; Cn = C.copy(); Cn[ok] = sums[ok] / cnt[ok, None]
        delta = np.sqrt(((Cn - C) ** 2).sum(1)); C = Cn
        order = np.argsort(delta)[::-1]; m1 = delta[order[0]]; m2 = delta[order[1]] if k > 1 else 0.0
        cc = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(2)); np.fill_diagonal(cc, np.inf)
        s = 0.5 * cc.min(1) if k > 1 else np.full(k, np.inf)
        D = m1; tau = np.sqrt(tau2) if np.isfinite(tau2) else np.inf
        lab_old = lab.copy(); kept_old = kept.copy()
        work = _tidal_pass(X, C, s, delta, m1, m2, int(order[0]), lab, r, lo, low,
                           tau - D if np.isfinite(tau) else np.inf, tau + D if np.isfinite(tau) else np.inf,
                           status, dex)
        work_total += int((work == 1).sum()) + k * int((work == 2).sum())
        if z > 0:
            sure = status == 1; near = status == 3
            rank = (n - z) - int(sure.sum())
            E = dex[near]
            tau2 = np.partition(E, rank - 1)[rank - 1] if 0 < rank <= len(E) else (E.max() if len(E) else tau2)
            kept = sure | (near & (dex <= tau2))
        else:
            kept = np.ones(n, np.bool_)
        changed = _tidal_update(X, lab_old, kept_old, lab, kept, sums, cnt)
        if it % resync == 0:                          # guard against floating-point drift of the incremental sums
            sums, cnt = _sums_kernel(X, lab, kept, k)
        if changed <= stop_frac * n:
            break
    dist = _own_dist(X, C, lab)
    cost = float(np.partition(dist, n - z - 1)[:n - z].sum()) if z > 0 else float(dist.sum())
    if stats is not None:
        stats.update(iterations=it, rows=n, work_dist=work_total, work_plain=n * k * (it + 1))
    return C.astype(np.float32), cost


# OPE-means v3 (iteration 16, frozen for the final run): v2 with tidal-locking trimmed Lloyd, stopping once at most
# 1e-4 of the rows change centre or kept/trimmed status.
OPE_V3 = dict(ls=dict(fast_top=10, fast="tidal", top=1, moves="both", tidal_stop=1e-4), starts="auto",
              max_moves=0, sample=500_000, seed_n=50_000, select="full")


# =================================================================================================================
# Murmuration seeding (iteration 17): start the search at the density peaks, as a flock gathers around its leaders.
#  * Gaussian surface: each point's density rho is read from the sphere through its K-th nearest neighbour
#    (rho = 1 / mean squared distance to its K nearest neighbours: more points inside a small surface = denser).
#  * Ant trail: delta = distance to the nearest *denser* point; a cluster centre is dense and far from anything
#    denser, so leaders maximise gamma = rho * delta (density peaks, Rodriguez & Laio, Science 2014).
#  * Flock cohesion: each leader takes a few mean-shift steps to the mean of its K neighbours.
#  * Outliers are sparse, so they cannot lead: the z/n least dense points are excluded.
# =================================================================================================================

def murmuration_seed(S, k, z_frac, rng, m=20_000, K=32, cohesion=2):
    import faiss
    P = np.ascontiguousarray(S[rng.choice(len(S), min(m, len(S)), replace=False)], dtype=np.float32)
    n = len(P)
    D, I = faiss.knn(P, P, K + 1)
    rho = 1.0 / (D[:, 1:].mean(1).astype(np.float64) + 1e-12)
    cut = np.quantile(rho, min(0.5, 2 * z_frac)) if z_frac > 0 else -np.inf
    ok = rho > cut                                           # sparse points cannot lead
    order = np.argsort(-rho); rank = np.empty(n, np.int64); rank[order] = np.arange(n)
    delta = np.full(n, np.inf)
    for i in range(n):                                       # nearest denser point among the K neighbours
        for j, dist in zip(I[i, 1:], D[i, 1:]):
            if rank[j] < rank[i]:
                delta[i] = dist; break
    far = np.flatnonzero(~np.isfinite(delta))                # no denser neighbour nearby: search all denser points
    for i in far:
        denser = order[:rank[i]]
        delta[i] = ((P[denser] - P[i]) ** 2).sum(1).min() if len(denser) else np.inf
    top = order[0]; delta[top] = np.nanmax(delta[np.isfinite(delta)]) if np.isfinite(delta).any() else 1.0
    gamma = np.where(ok, rho * np.sqrt(delta), -np.inf)
    leaders = np.argsort(-gamma)[:k]
    C = P[leaders].astype(np.float64)
    for _ in range(cohesion):                                # flock cohesion: move to the local mean
        _, nb = faiss.knn(C.astype(np.float32), P, K)
        C = P[nb].mean(1).astype(np.float64)
    return C


def compass_seed(S, k, z_frac, rng):
    """Compass seeding (the global-centre idea): from the global (trimmed) centre, split the data by its sign
    pattern along the top principal directions and by distance, and take the k most populated regions' means."""
    X = S.astype(np.float64); mu = np.median(X, 0)
    E = X - mu; r = np.sqrt((E ** 2).sum(1))
    keep = r <= np.quantile(r, 1 - min(0.5, 2 * z_frac)) if z_frac > 0 else np.ones(len(X), bool)
    E, r = E[keep], r[keep]
    w, V = np.linalg.eigh(np.cov(E.T)); V = V[:, ::-1]
    nb = min(X.shape[1], max(1, int(np.ceil(np.log2(k))) + 1))
    codes = ((E @ V[:, :nb]) > 0).astype(np.int64) @ (1 << np.arange(nb))
    shell = (r > np.median(r)).astype(np.int64)
    key = codes * 2 + shell
    ids, cnt = np.unique(key, return_counts=True)
    top = ids[np.argsort(-cnt)[:k]]
    C = np.array([X[keep][key == t].mean(0) for t in top])
    if len(C) < k:
        C = np.vstack([C, X[keep][rng.choice(keep.sum(), k - len(C), replace=False)]])
    return C


# =================================================================================================================
# Eclipse scoring for up to 4 changed centres (iteration 22): each row keeps its 5 nearest centres, so at least one
# untouched centre is always among them when k >= 5; rows of a k < 5 problem fall back to the changed centres.
# =================================================================================================================

@njit(parallel=True, cache=True)
def _one_shot_kernel4(S, I5, V5, newC, chidx, nch):
    nc, n, d, m = newC.shape[0], S.shape[0], S.shape[1], I5.shape[1]
    out = np.empty((nc, n))
    for c in prange(nc):
        for i in range(n):
            best = np.inf
            for j in range(m):
                idx = I5[i, j]; hit = False
                for q in range(nch[c]):
                    if idx == chidx[c, q]:
                        hit = True
                if not hit:
                    best = V5[i, j]
                    break
            for q in range(nch[c]):
                s = 0.0
                for t in range(d):
                    diff = S[i, t] - newC[c, q, t]
                    s += diff * diff
                if s < best:
                    best = s
            out[c, i] = best if best > 0.0 else 0.0
    return out


def _one_shot_costs4(Ss, C, zss, cands, changed):
    Ss64 = Ss.astype(np.float64); n = len(Ss); k = len(C)
    Dall = (Ss64 ** 2).sum(1)[:, None] - 2 * Ss64 @ C.T.astype(np.float64) + (C.astype(np.float64) ** 2).sum(1)[None, :]
    m = min(5, k)
    I5 = np.argsort(Dall, 1)[:, :m]; V5 = np.take_along_axis(Dall, I5, 1)
    nc = len(cands); chidx = np.full((nc, 4), -1, np.int64); nch = np.zeros(nc, np.int64)
    newC = np.zeros((nc, 4, Ss.shape[1]))
    for c, (C2, ch) in enumerate(zip(cands, changed)):
        nch[c] = len(ch); chidx[c, :len(ch)] = ch; newC[c, :len(ch)] = C2[ch]
    dd = _one_shot_kernel4(Ss64, I5.astype(np.int64), V5, newC, chidx, nch)
    if zss > 0:
        dd = np.partition(dd, n - zss, axis=1)[:, :n - zss]
    return list(dd.sum(1))


# OPE-means v4 (iteration 23): v3 + Levy flight (up to 3 rounds of two-centre jumps when no single move helps, on their
# own random stream, so a run in which no jump succeeds is identical to v3).
OPE_V4 = dict(ls=dict(fast_top=10, fast="tidal", top=1, moves="both", tidal_stop=1e-4, levy=3), starts="auto",
              max_moves=0, sample=500_000, seed_n=50_000, select="full")


# OPE-means v5 (iteration 25): v4 + independent starts on independent samples for data larger than the sample
# (2 starts, each its own 500k-row sample, compared by full-data cost). Small data are unchanged from v4.
OPE_V5 = dict(ls=dict(fast_top=10, fast="tidal", top=1, moves="both", tidal_stop=1e-4, levy=3), starts="auto",
              large_starts=2, resample=True, max_moves=0, sample=500_000, seed_n=50_000, select="full")
