"""README, "Checks the code must pass", at small size (check 4 at the write-up's size, 100 tasks).

1. Identity: after every trained task Σ_{e∈E_t} û_e = Θ_t up to the leftover (1 − α), and Ω changes only inside the
   gate (facts (i)–(iii) of Section sec:dict).
2. With δ₀ = 100 the measured 𝒫_e equals 𝒫_e^pred (A = I) at every task.
3. B1: the trained item's loss goes to 0 while 𝒫_e of its pools stays at the Π_K plateau.
4. Part A reproduces the write-up's check (loss on arrival about 5·10⁻³ of the value over tasks 31–100).

and the answer the README looks for, at small size: B4–B6 settle, B1–B3 do not, with the plateaus of Π_K.
"""
from dataclasses import asdict

import numpy as np
import pytest

import analysis as AN
import curricula as CU
import jax_kernel as JK
import pool_settling as PS


def cell(seeds=4, **kw):
    base = dict(curriculum="random", m=6, s=3, n0=5, lam=4.0, T=150)
    base.update(kw)
    runs = [PS.Run(seed=s, **base) for s in range(seeds)]
    res = dict(JK.simulate_batch(runs), runs=[asdict(r) for r in runs], backend="jax")
    return res, AN.derive(res)


@pytest.mark.parametrize("delta0", [0.0, 1.0])
def test_check1_identity(delta0):
    """Θ̂_t = Σ_{e∈E_t} û_e (eq. elgate) to rounding; Σ_{e∈E_t} û_e − Θ_t after the task is the leftover, at most a
    few times 1 − α of the residual on arrival; the literal step changes no row of Ω outside the gate."""
    res, d = cell(delta0=delta0, T=60)
    tk = res["task"]
    assert tk["sum_id"].max() < 1e-12
    leftover = np.sqrt(tk["L_after"] / tk["L_before"])
    ok = tk["L_before"] > 1e-20 * d["value"]
    assert ok.sum() > 100
    assert np.all(leftover[ok] < 2.0 * (1 - d["alpha"]))
    assert np.nanmean(d["realized"]) > d["alpha"] - 1e-3                              # the readout adds to α
    lit = PS.simulate(PS.Run(seed=0, m=6, s=3, n0=5, delta0=delta0, T=20), literal=True)
    assert np.all(lit["task"]["dOm_out"] == 0.0)


def test_check2_large_delta0_equal_write():
    """δ₀ = 100: every unit writes the same (a_i² ≈ δ₀) and the readout hardly moves, so the measured pool error is
    the ledger-only prediction with A = I at every task and pool down to 10⁻⁸ (run_stream's floor). The small
    differences compound with the tasks, so at n₀ = 5 the last decades are off by up to 9 %; at n₀ = 25 by 3 %."""
    _, d = cell(delta0=100.0, T=150, n0=25)
    rel = AN.rel_error(d["P"], d["pred"]["I"], 1e-8)
    assert np.isfinite(rel).sum() > 1000
    assert np.nanmax(np.abs(rel)) < 0.05
    assert np.nanmedian(np.abs(rel)) < 0.005
    assert abs(np.nanmean(d["factor"]) / np.nanmean(d["factor_I"]) - 1) < 1e-3


@pytest.mark.parametrize("delta0", [0.0, 100.0])
def test_check3_one_item(delta0):
    """B1: the trained item's loss goes to 0; its pools stop at the Π_K plateau (each holds about 1/s of the sum, far
    from settled); the other pools are never touched."""
    res, d = cell(curriculum="one", delta0=delta0, T=60, n0=25)
    assert np.all(d["after"][:, -1] < 1e-20)
    E = CU.items("one", 6, 3)[0]
    out = np.setdiff1d(np.arange(6), E)
    P = d["P"]
    for key in ("I", "A"):
        np.testing.assert_allclose(P[:, -1][:, E], d["pred"][key][:, -1][:, E], rtol=0.05)
    assert np.all(P[:, -1][:, E] > 0.1)
    np.testing.assert_allclose(P[:, :, out], np.repeat(P[:, :1, out], P.shape[1], 1), rtol=1e-13)  # 1st is another jit
    if delta0 == 100.0:
        np.testing.assert_allclose(P[:, -1][:, E], d["pred"]["I"][:, -1][:, E], rtol=1e-3)


def test_check4_writeup_number():
    """Part A at the write-up's size (N = 200, (m, s) = (8, 3), n₀ = 25, λ = 4, δ₀ = 0; three seeds as there): the
    loss on arrival over the value, mean over tasks 31–100, is about 5·10⁻³ (Section sec:check)."""
    _, d = cell(seeds=3, m=8, s=3, n0=25, T=100)
    v = float(np.mean(d["arrival"][:, 30:100]))
    assert 2e-3 < v < 1.2e-2, v
    assert np.mean(d["arrival"][:, :10]) > 0.3                                       # 0.59 over tasks 1–10 there


def test_answer_at_small_size():
    """Full rank (B4–B6) settles below 10⁻²; rank < m (B1–B3) does not, at the plateau Π_K gives."""
    for cur in ("random", "chain", "minimal"):
        _, d = cell(curriculum=cur, m=5, s=2, n0=4, T=300, seeds=3)
        assert d["rank_items"] == 5
        assert np.all(d["P"][:, -1] < 1e-2), cur
    for cur, m, s in (("one", 6, 3), ("blocks", 6, 3), ("tied", 6, 3)):
        _, d = cell(curriculum=cur, m=m, s=s, T=150, seeds=3)
        assert d["rank_items"] < m
        assert np.any(d["P"][:, -1] > 0.1), cur
        top = d["P"][:, -1].max(1)
        np.testing.assert_allclose(top, d["pred"]["A"][:, -1].max(1), rtol=0.1)
