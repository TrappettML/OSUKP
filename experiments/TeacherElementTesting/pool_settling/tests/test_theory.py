"""The README's theory before any run, with no network: (a) identifiability, (b) eqs. poolstep and poolrate,
(c) the ledger maps Π_K, (d) the oblique projection; settling times and fitted rates."""
import itertools
import math

import numpy as np
import pytest

import analysis as AN
import curricula as CU
import pool_settling as PS

README_TABLE = {(8, 3): (51 / 56, 11.2, 49, 74), (10, 5): (17 / 18, 18.0, 81, 121), (16, 3): (227 / 240, 18.5, 83, 124),
                (16, 8): (29 / 30, 30.0, 136, 204), (32, 4): (241 / 248, 35.4, 161, 241)}


def test_readme_table():
    """README (b): factor per task, tasks per e-fold m(m − 1)/(m − s), tasks to 10⁻² and 10⁻³ (rounded there)."""
    for (m, s), (f, ef, t2, t3) in README_TABLE.items():
        assert abs(PS.rate_bound(m, s) - f) < 1e-12
        assert abs(PS.efold_bound(m, s) - ef) < 0.05
        assert round(PS.tasks_to(m, s, 1e-2)) == t2 and round(PS.tasks_to(m, s, 1e-3)) == t3


def kaczmarz(Delta, sets, alpha=1.0, A=None):
    """eq. (proj) applied directly to pool-space errors Δ (m, d): the residual of the task removed (fraction α) and
    divided among its pools equally (or ∝ A_e)."""
    out = [Delta.copy()]
    for k, E in enumerate(sets):
        r = Delta[E].sum(0)
        w = np.full(len(E), 1 / len(E)) if A is None else A[k][E] / A[k][E].sum()
        Delta = Delta.copy()
        Delta[E] -= alpha * w[:, None] * r[None, :]
        out.append(Delta)
    return np.array(out)


@pytest.mark.parametrize("alpha,useA", [(1.0, False), (0.9, False), (1.0, True), (0.7, True)])
def test_ledger_maps_are_the_projection(alpha, useA):
    """README (c), (d): Δ_K = Π_K Δ₀ and 𝒫_e^pred = [Π_K C₀ Π_Kᵀ]_ee/b_e, for the equal and the oblique write."""
    rng = np.random.default_rng(0)
    m, s, T, d = 6, 3, 30, 17
    sets = CU.sequence("random", m, s, T, 3)
    Delta0 = rng.standard_normal((m, d))
    A = rng.uniform(0.5, 2.0, (T, m)) if useA else None
    direct = kaczmarz(Delta0, sets, alpha, A)
    Pi = PS.ledger_maps(sets, m, alpha, A)
    np.testing.assert_allclose(np.einsum("kij,jd->kid", Pi, Delta0), direct, atol=1e-12)
    b = rng.uniform(0.1, 0.5, m)
    pred = PS.predict(Pi, Delta0 @ Delta0.T / d, b)
    np.testing.assert_allclose(pred, np.sum(direct ** 2, -1) / d / b[None, :], atol=1e-12)


def test_equal_write_is_an_orthogonal_projection():
    """At α = 1 every step I − ιιᵀ/s is symmetric and idempotent; the oblique step removes the whole residual and
    leaves the pools outside the item alone."""
    m = 7
    for E in ([0, 3, 5], [1, 2]):
        io = CU.membership(np.array([E]), m)[0]
        Pk = np.eye(m) - np.outer(io, io) / io.sum()
        np.testing.assert_allclose(Pk, Pk.T, atol=1e-15)
        np.testing.assert_allclose(Pk @ Pk, Pk, atol=1e-15)
        A = np.linspace(0.5, 3, m)
        Po = PS.ledger_maps(np.array([E]), m, 1.0, A[None])[1]
        np.testing.assert_allclose(io @ Po, 0.0, atol=1e-14)                        # the residual is removed
        out = np.setdiff1d(np.arange(m), E)
        np.testing.assert_allclose(Po[out], np.eye(m)[out], atol=1e-15)               # other pools untouched


def test_poolstep():
    """eq. poolstep: under eq. (proj), 𝒫(t + 1) = 𝒫(t) − L_{t+1}(t)/s, with 𝒫 = Σ_e|Δ_e|²/(2D), L = |Σ_{e∈E}Δ_e|²/(2D)."""
    rng = np.random.default_rng(1)
    m, s, d = 8, 3, 23
    Delta = rng.standard_normal((m, d))
    for E in CU.sequence("random", m, s, 20, 0):
        L = np.sum(Delta[E].sum(0) ** 2) / (2 * d)
        Pbefore = np.sum(Delta ** 2) / (2 * d)
        Delta = kaczmarz(Delta, [E])[-1]
        assert abs(np.sum(Delta ** 2) / (2 * d) - (Pbefore - L / s)) < 1e-12


@pytest.mark.parametrize("m,s", [(8, 3), (10, 5), (6, 1), (7, 6)])
def test_poolrate(m, s):
    """eq. poolrate: averaged over a uniform s-subset, one task leaves at most the factor 1 − (m − s)/(m(m − 1)) of
    the pool error, with equality on errors orthogonal to 1 (the smallest eigenvalue of E[ιιᵀ]/s)."""
    rng = np.random.default_rng(2)
    sets = CU.all_sets(m, s)
    M = CU.membership(sets, m)
    EM = M.T @ M / len(sets) / s
    ev = np.linalg.eigvalsh(EM)
    assert abs(ev[0] - (m - s) / (m * (m - 1))) < 1e-12
    for _ in range(5):
        Delta = rng.standard_normal((m, 4))
        after = np.mean([np.sum(kaczmarz(Delta, [E])[-1] ** 2) for E in sets])
        assert after <= PS.rate_bound(m, s) * np.sum(Delta ** 2) + 1e-12
    Delta = rng.standard_normal((m, 4))
    Delta -= Delta.mean(0)                                                            # orthogonal to 1
    after = np.mean([np.sum(kaczmarz(Delta, [E])[-1] ** 2) for E in sets])
    assert abs(after - PS.rate_bound(m, s) * np.sum(Delta ** 2)) < 1e-12


def test_identifiability():
    """README (a): Π_K → 0 when the trained items have rank m; for rank r < m the error along the null space keeps its
    starting value (B3: the direction e₀ − e₁)."""
    m, s = 8, 3
    Pi = PS.ledger_maps(CU.sequence("random", m, s, 600, 0), m)
    assert np.abs(Pi[-1]).max() < 1e-10
    sets = CU.sequence("tied", m, s, 600, 0)
    Pi = PS.ledger_maps(sets, m)
    V = CU.null_space(CU.items("tied", m, s), m)
    assert V.shape == (1, m)
    v = np.zeros(m); v[0], v[1] = 1, -1
    assert abs(abs(V[0] @ v) / math.sqrt(2) - 1) < 1e-12
    np.testing.assert_allclose(Pi[-1], V.T @ V, atol=1e-10)                         # → the projector on the null space
    for k in (1, 10, 100):
        np.testing.assert_allclose(V @ Pi[k], V, atol=1e-12)                          # never moved


def test_settling_time():
    P = np.array([[1.0, 0.5, 0.05, 0.2, 0.009, 0.001, 0.0005],
                  [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
                  [1.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]).T[None]                       # (1, T + 1, 4)
    np.testing.assert_array_equal(AN.settling_time(P, 0.1)[0], [4, np.nan, 2, 0])
    np.testing.assert_array_equal(AN.settling_time(P, 0.01)[0], [4, np.nan, 2, 0])
    np.testing.assert_array_equal(AN.settling_time(P, 0.001)[0], [6, np.nan, 2, 0])
    sets = np.array([[0, 1], [0, 2], [0, 1], [2, 3], [1, 3], [0, 2]])
    led = CU.ledger(sets, 4)
    st = AN.settling(None, P, {k: v[None] for k, v in led.items()}, eps=(0.1,))[0.1]
    np.testing.assert_array_equal(st["with_e"][0], [3, np.nan, 1, 0])                 # c_e at T_e: tasks with e
    np.testing.assert_array_equal(st["combos"][0], [3, np.nan, 2, 0])                 # distinct sets at T_e
    assert np.isnan(st["T"][0])


def test_fit_factor():
    k = np.arange(300)
    np.testing.assert_allclose(AN.fit_factor(2.0 * 0.9 ** k), 0.9, rtol=1e-10)
    assert np.isnan(AN.fit_factor(np.full(300, 0.5)))                                # a plateau has no rate
    y = 0.9 ** k
    y[50] = np.nan
    assert np.isnan(AN.fit_factor(y))                                                # a diverged run has none either
