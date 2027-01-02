"""Tests for OPE-means (aries/opemeans.py): the exactness claims of the report and an end-to-end smoke test.
Run: python -m pytest -q tests/test_opemeans.py"""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aries import opemeans as om  # noqa: E402


def brute_robust(X, C, z):
    d = ((X[:, None, :].astype(np.float64) - C[None].astype(np.float64)) ** 2).sum(2).min(1)
    return float(np.sort(d)[:len(d) - z].sum()) if z else float(d.sum())


def blobs(n=4000, k=6, d=5, seed=0, out=0.01):
    r = np.random.default_rng(seed)
    mu = r.normal(0, 6, (k, d))
    X = np.vstack([mu[i] + r.normal(0, 1, (n // k, d)) for i in range(k)])
    z = int(out * len(X))
    X = np.vstack([X, r.uniform(-20, 20, (z, d))]).astype(np.float32)
    return X, z


def test_robust_cost_matches_brute_force():
    X, z = blobs()
    C = X[np.random.default_rng(1).choice(len(X), 6, replace=False)]
    assert om.robust_cost(X, C, z) == pytest.approx(brute_robust(X, C, z), rel=1e-6)


@pytest.mark.parametrize("k", [3, 5, 10])
def test_eclipse_kernel_is_exact(k):
    """Proposition 1: with the 3 nearest centres, every move changing <= 2 centres is scored exactly."""
    X, z = blobs(k=k, seed=k)
    r = np.random.default_rng(2)
    C = X[r.choice(len(X), k, replace=False)].astype(np.float64)
    cands, changed = [], []
    for t in range(k):
        C2 = C.copy(); C2[t] = X[r.integers(len(X))]; cands.append(C2); changed.append([t])      # re-seed
        s = (t + 1) % k
        C2 = C.copy(); C2[t] = C[s] - 0.3; C2[s] = C[s] + 0.3; cands.append(C2); changed.append([s, t])  # split
    got = om._one_shot_costs(X, C, z, cands, changed)
    for c, g in zip(cands, got):
        assert g == pytest.approx(brute_robust(X, c, z), rel=1e-9)


def test_eclipse_kernel4_is_exact():
    """The Levy-flight kernel: 5 nearest centres, up to 4 changed."""
    k = 10
    X, z = blobs(k=k, seed=3)
    r = np.random.default_rng(4)
    C = X[r.choice(len(X), k, replace=False)].astype(np.float64)
    cands, changed = [], []
    for _ in range(20):
        m = int(r.integers(1, 5)); T = list(r.choice(k, m, replace=False))
        C2 = C.copy(); C2[T] = X[r.choice(len(X), m)]; cands.append(C2); changed.append([int(t) for t in T])
    got = om._one_shot_costs4(X, C, z, cands, changed)
    for c, g in zip(cands, got):
        assert g == pytest.approx(brute_robust(X, c, z), rel=1e-9)


def test_tidal_locking_reaches_the_same_fixed_point_as_hamerly():
    """Proposition 2: tidal locking skips work but not results."""
    X, z = blobs(n=6000, k=8, d=4, seed=5)
    C0 = X[np.random.default_rng(6).choice(len(X), 8, replace=False)]
    Ch, ch = om.trimmed_lloyd_hamerly(X, C0, z, iters=500, tol=0.0)
    Ct, ct = om.trimmed_lloyd_tidal(X, C0, z, iters=500, stop_frac=0.0)
    assert ct == pytest.approx(ch, rel=1e-9)
    assert np.allclose(np.sort(Ct, 0), np.sort(Ch, 0), atol=1e-4)
    assert ct == pytest.approx(brute_robust(X, Ct, z), rel=1e-6)


def test_ope_means_v5_end_to_end():
    X, z = blobs(n=6000, k=6, d=3, seed=7)
    C, cost, info = om.ope_means(X, 6, z, seed=0, **om.OPE_V5)
    assert C.shape == (6, 3)
    assert cost == pytest.approx(brute_robust(X, C, z), rel=1e-5)
    # the search must do at least as well as seeding + trimmed Lloyd from the same seed
    r = np.random.default_rng(0)
    C0 = om.trimmed_dsquared_seed(X.astype(np.float64), 6, z / len(X), r)
    _, c0 = om.trimmed_lloyd_tidal(X, C0, z, iters=200, stop_frac=0.0)
    assert cost <= c0 * (1 + 1e-6)


def test_trace_does_not_change_the_result():
    X, z = blobs(n=3000, k=5, d=3, seed=8)
    a = om.ope_means(X, 5, z, seed=1, **om.OPE_V5)
    cfg = dict(om.OPE_V5); cfg["ls"] = dict(cfg["ls"], trace=[])
    b = om.ope_means(X, 5, z, seed=1, **cfg)
    assert a[1] == b[1] and np.array_equal(a[0], b[0])
    assert cfg["ls"]["trace"][0][0] == "start"


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_bad_values_raise_instead_of_giving_a_unclear_error(bad):
    x = np.random.default_rng(0).standard_normal((2000, 8)).astype("float32")
    x[7, 3] = bad
    with pytest.raises(ValueError, match="NaN"):
        om.ope_means(x, 5, 10, **om.OPE_V5)


@pytest.mark.parametrize("k", [0, -1, 2.5, 2001])
def test_bad_k_says_what_is_allowed(k):
    x = np.random.default_rng(0).standard_normal((2000, 8)).astype("float32")
    with pytest.raises(ValueError, match="k"):
        om.ope_means(x, k, 10, **om.OPE_V5)
