"""The README's quantities from a cell's records (``pool_settling.run_job``, merged over seeds): per pool, per task,
per seed; the ledger and the predictions of README (c); settling times and decay rates.

Arrays carry a leading seed axis B; state quantities have T + 1 rows (k = 0 is the start, k the state after task k),
task quantities T rows (task k at row k − 1).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

import curricula as CU
import pool_settling as PS

REALIZED_FLOOR = 1e-20          # the realized fraction of a task is taken where its loss on arrival is above this × value


def mean_se(x, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error over ``axis`` (the seeds); the s.e. is 0 for a single seed."""
    x = np.asarray(x, float)
    n = x.shape[axis]
    mu = np.nanmean(x, axis)
    se = np.nanstd(x, axis, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mu)
    return mu, se


def per_pool(res: dict) -> dict:
    """The table of README "What is measured", for every pool e, from ``K``, ``G``, ``off``, ``un2``:

    ``P`` pool error 𝒫_e = |û_e − √b_e U_e|²/(D b_e); ``Y`` (B, T + 1, m, m), Y_{e'e} = û_{e'}·U_e/(D√b_e) (row: pool,
    column: element); ``own`` Y_ee; ``cross`` Σ_{e'≠e} b_{e'}Y_{ee'}²/b_e; ``align`` cos(û_e, U_e); ``offd`` the part
    outside the span of the elements over b_e.  𝒫_e = (1 − Y_ee)² + cross + offd (``tests/test_kernel.py``).
    ``Pw`` the b-weighted mean Σ_e b_e𝒫_e/Σ_e b_e = 2𝒫/Σ_e b_e with 𝒫 of eq. poolerr, the quantity eq. poolrate
    bounds.
    """
    st, b = res["state"], np.asarray(res["b"], float)
    sqb = np.sqrt(b)
    K, G = st["K"], st["G"]
    m = b.shape[1]
    eye = np.eye(m)
    Y = (K + eye[None, None] * sqb[:, None, :, None]) / sqb[:, None, None, :]
    P = np.einsum("btee->bte", G) / b[:, None, :]
    offdiag = K * (1 - eye)[None, None]
    own = np.einsum("btee->bte", Y)
    return {"P": P, "Y": Y, "own": own, "cross": np.sum(offdiag ** 2, -1) / b[:, None, :],
            "align": own * sqb[:, None, :] / np.sqrt(st["un2"]), "offd": st["off"] / b[:, None, :],
            "Pw": np.einsum("btee->bt", G) / b.sum(1)[:, None]}


def ledgers(res: dict) -> dict:
    """``curricula.ledger`` of every seed, stacked: ``counts`` (B, T + 1, m), ``distinct`` (B, T + 1),
    ``distinct_e`` (B, T + 1, m), ``rank`` (B, T + 1)."""
    m = res["b"].shape[1]
    L = [CU.ledger(E, m) for E in res["E"]]
    return {k: np.stack([l[k] for l in L]) for k in L[0]}


def predictions(res: dict, alpha: float) -> dict:
    """README (c) and (d), per seed, from its own element sets and starting error C₀ = Gram matrix of Δ at k = 0:
    ``I`` with the equal write (A = I), ``A`` with the A_e measured at the start of every task; each with the leftover
    of eq. theta (``alpha``; 1 is eq. (proj)).  Per pool (B, T + 1, m), and b-weighted like ``Pw`` (``*_w``)."""
    b, G0, A = np.asarray(res["b"], float), res["state"]["G"][:, 0], res["state"]["A"]
    m = b.shape[1]
    out = {"I": [], "A": [], "I_w": [], "A_w": []}
    for i, E in enumerate(res["E"]):
        for key, Ak in (("I", None), ("A", A[i])):
            Pi = PS.ledger_maps(E, m, alpha, Ak)
            out[key].append(PS.predict(Pi, G0[i], b[i]))
            out[key + "_w"].append(np.einsum("kij,jl,kil->k", Pi, G0[i], Pi) / b[i].sum())
    return {k: np.stack(v) for k, v in out.items()}


def settling_time(P: np.ndarray, eps: float) -> np.ndarray:
    """T_e(ε): the first k after which 𝒫_e(k') < ε for every k' ≥ k to the end of the run; NaN if 𝒫_e(T) ≥ ε.
    ``P`` (…, T + 1, m) → (…, m).  A non-finite 𝒫_e (a diverged run) counts as not below ε."""
    above = ~(np.asarray(P) < eps)
    T1 = above.shape[-2]
    any_above = above.any(-2)
    last = T1 - 1 - np.argmax(above[..., ::-1, :], axis=-2)        # the last k with 𝒫_e(k) ≥ ε
    out = np.where(any_above, last + 1.0, 0.0)
    return np.where(out > T1 - 1, np.nan, out)


def at_task(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """``x`` (B, T + 1[, m]) read at the task numbers ``k`` (B, m) (NaN stays NaN): a ledger count at the settling
    time."""
    B, m = k.shape
    ok = np.isfinite(k)
    kk = np.where(ok, k, 0).astype(int)
    if x.ndim == 2:
        v = np.take_along_axis(x, kk, axis=1)
    else:
        v = np.take_along_axis(x, kk[:, None, :], axis=1)[:, 0]
    return np.where(ok, v.astype(float), np.nan)


def settling(res: dict, P: np.ndarray, led: dict, eps: Sequence[float] = PS.EPS) -> dict:
    """{ε: {"tasks", "with_e", "combos", "combos_e"}} of (B, m): T_e(ε) in trained tasks, in tasks containing e, in
    distinct combinations trained so far, and in distinct combinations containing e; plus "T" (B,) = max_e T_e(ε),
    NaN if any pool is not settled."""
    out = {}
    for e in eps:
        k = settling_time(P, e)
        out[e] = {"tasks": k, "with_e": at_task(led["counts"], k), "combos": at_task(led["distinct"], k),
                  "combos_e": at_task(led["distinct_e"], k),
                  "T": np.where(np.isfinite(k).all(1), np.nanmax(np.where(np.isfinite(k), k, -1), 1), np.nan)}
    return out


def fit_factor(y: np.ndarray, lo: float = 1e-8, hi: float = 1e-1, decades: float = 2.0) -> float:
    """The decay factor per task of a curve ``y`` (T + 1,): exp of the slope of log y against k over the tasks from the
    first with y/y(0) < ``hi`` to the last with y/y(0) > ``lo``; NaN when fewer than 5 tasks are in that window or the
    curve falls by less than ``decades`` over it (a plateau, B1–B3)."""
    y = np.asarray(y, float)
    if not np.all(np.isfinite(y)):
        return float("nan")
    r = y / y[0]
    below = np.flatnonzero(r < hi)
    above = np.flatnonzero(r > lo)
    if not len(below) or not len(above):
        return float("nan")
    k0, k1 = int(below[0]), int(above[-1])
    if k1 - k0 < 4:
        return float("nan")
    if np.log10(y[k0] / y[k1]) < decades:
        return float("nan")
    k = np.arange(k0, k1 + 1)
    return float(np.exp(np.polyfit(k, np.log(y[k0:k1 + 1]), 1)[0]))


def derive(res: dict) -> dict:
    """Everything the scripts and figures use, for one cell.  ``res``: a merged job result (``runs``, ``b``, ``E``,
    ``state``, ``task``)."""
    r0 = PS.Run(**res["runs"][0])
    out = per_pool(res)
    led = ledgers(res)
    pred = predictions(res, r0.alpha)
    tk = res["task"]
    v = np.asarray(res["b"], float)[:, None, :] * CU.membership(res["E"], r0.m)
    value = v.sum(-1) / 2                                                       # eq. value: v_t = B_t/2
    with np.errstate(invalid="ignore", divide="ignore"):                     # above rounding only
        realized = np.where(tk["L_before"] > REALIZED_FLOOR * value, 1 - np.sqrt(tk["L_after"] / tk["L_before"]), np.nan)
    T1 = out["P"].shape[1]
    out.update(ledger=led, pred=pred, settle=settling(res, out["P"], led),
               arrival=tk["L_before"] / value, after=tk["L_after"] / value, realized=realized, value=value,
               bound=PS.rate_bound(r0.m, r0.s) ** np.arange(T1),
               factor=np.array([fit_factor(y) for y in out["Pw"]]),
               factor_I=np.array([fit_factor(y) for y in pred["I_w"]]),
               factor_A=np.array([fit_factor(y) for y in pred["A_w"]]),
               diverged=~np.all(np.isfinite(res["state"]["G"]), axis=(1, 2, 3)),
               run=r0, alpha=r0.alpha, rank_items=CU.rank(CU.items(r0.curriculum, r0.m, r0.s, 0), r0.m))
    return out


def rel_error(meas: np.ndarray, pred: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """meas/pred − 1 where pred > ``floor`` (above rounding), NaN elsewhere."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(pred > floor, meas / pred - 1.0, np.nan)
