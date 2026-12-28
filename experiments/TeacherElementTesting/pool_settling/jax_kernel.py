"""The GPU path of pool_settling: ``pool_settling.simulate`` in JAX, batched over the seeds of a cell.

The same explicit weights (θ ∈ ℝ^{N×D}, a ∈ ℝ^N), the same setup draws (made on the host by
``pool_settling.make_setup``, so every backend reads the same numbers), the same step and the same records
(``pool_settling.STATE_KEYS``, ``TASK_KEYS``); ``tests/test_kernel.py`` holds them equal to the NumPy reference to
rounding.

Device (JAX, float64): one ``lax.scan`` over a chunk of tasks, ``vmap``'d over the seeds.  A task gathers the n̄
rows of its gate (indices per seed, so the seeds may have different element sets), runs the n_s steps of eq. pop
and the projection on them in a ``fori_loop`` and scatters them back: fact (iii) of Section sec:dict, a task changes
only the rows inside its gate (recorded, ``dOm_out``).  The measurements of every pool follow each task.  Placement
over the cards is ``sscl_core.pool`` (``--gpus``), one cell per job.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

import curricula as CU
import pool_settling as PS

DEFAULT_CHUNK = 50            # tasks per device call; ``MUP_CHUNK`` or ``--chunk`` overrides


def _jax():
    import sscl_core._x64  # noqa: F401  (x64 before any array)
    import jax
    import jax.numpy as jnp
    return jax, jnp


def chunk_size(chunk: Optional[int] = None) -> int:
    if chunk:
        return int(chunk)
    env = os.environ.get("MUP_CHUNK")
    return max(1, int(env)) if env else DEFAULT_CHUNK


@lru_cache(maxsize=16)
def _fns(N: int, D: int, m: int, n0: int, s: int, n_s: int):
    """(measure, chunk): the compiled, seed-``vmap``'d measurement of a state and scan over a chunk of tasks."""
    jax, jnp = _jax()
    lax = jax.lax
    nbar = float(s * n0)
    sqD = math.sqrt(D)

    def project(th, ag, d0):
        """``pool_settling.project`` on the gathered rows (all active)."""
        A = ag * ag
        Bq = jnp.sum(th * th, 1) / D
        AB = A * Bq
        big = 0.5 * (jnp.abs(d0) + jnp.sqrt(d0 * d0 + 4.0 * AB))
        small = jnp.where(big > 0, AB / jnp.where(big > 0, big, 1.0), 0.0)
        Ap = jnp.where(d0 >= 0, big, small)
        Bp = jnp.where(d0 >= 0, small, big)
        fac = jnp.where(Bq > 0, jnp.sqrt(Bp / jnp.where(Bq > 0, Bq, 1.0)), 1.0)
        return th * fac[:, None], jnp.sign(ag) * jnp.sqrt(Ap)

    def measure(theta, a, U, sqb, pools):
        """``pool_settling.measure``: the records of one state, and the pool maps."""
        ap, thp = a[pools], theta[pools]                          # (m, n0), (m, n0, D)
        uh = jnp.einsum("en,end->ed", ap, thp) / nbar
        Delta = uh - (U * sqb[None, :]).T
        K = Delta @ U / D
        perp = Delta - K @ U.T
        proj = jnp.einsum("end,de->en", thp, U)
        cos = jnp.sign(ap) * proj / (jnp.sqrt(jnp.einsum("end,end->en", thp, thp)) * sqD)
        rec = {"K": K, "G": Delta @ Delta.T / D, "off": jnp.sum(perp * perp, 1) / D, "un2": jnp.sum(uh * uh, 1) / D,
               "A": jnp.sum(ap * ap, 1), "cos": cos}
        return rec, uh

    def task(st, inp, p):
        theta, a = st["theta"], st["a"]
        gidx, psi, inE, valid = inp["gidx"], inp["psi"], inp["inE"], inp["valid"]
        U, sqb, pools, lam, d0 = p["U"], p["sqb"], p["pools"], p["lam"], p["delta0"]
        Theta = U @ psi
        th, ag = theta[gidx], a[gidx]
        r0 = th.T @ ag / nbar - Theta
        L_before = r0 @ r0 / (2 * D)
        abar2 = ag @ ag / nbar
        he = lam / (n_s * abar2)

        def step(_, c):                                          # eq. pop on the gate's rows, then the projection
            th_, ag_ = c
            r = th_.T @ ag_ / nbar - Theta
            da = -he * (th_ @ r) / D
            th_ = th_ - he * jnp.outer(ag_, r)
            return project(th_, ag_ + da, d0)

        th1, ag1 = lax.fori_loop(0, n_s, step, (th, ag))
        on = valid > 0
        theta1 = jnp.where(on, theta.at[gidx].set(th1), theta)
        a1 = jnp.where(on, a.at[gidx].set(ag1), a)
        outside = 1.0 - jnp.zeros(N).at[gidx].set(1.0)
        dOm_out = jnp.max(jnp.abs(a1[:, None] * theta1 - a[:, None] * theta) * outside[:, None])
        Th = theta1[gidx].T @ a1[gidx] / nbar
        r1 = Th - Theta
        rec, uh = measure(theta1, a1, U, sqb, pools)
        rec.update(L_before=L_before, L_after=r1 @ r1 / (2 * D), abar2=abar2,
                   sum_id=jnp.max(jnp.abs(Th - inE @ uh)), dOm_out=dOm_out)
        return {"theta": theta1, "a": a1}, rec

    def chunk_fn(state, p, inputs):
        return lax.scan(lambda c, x: task(c, x, p), state, inputs)

    meas = jax.jit(jax.vmap(lambda th, a, U, sqb, pools: measure(th, a, U, sqb, pools)[0]))
    return meas, jax.jit(jax.vmap(chunk_fn), donate_argnums=(0,))


def simulate_batch(runs: Sequence[PS.Run], chunk: Optional[int] = None, progress=None) -> dict:
    """The runs of one cell (same T, N, D, m, s, n₀, n_s; any seeds) as one batch on the device.

    Returns what ``pool_settling.stack`` of the NumPy ``simulate`` results returns: ``b`` (B, m), ``E`` (B, T, s),
    ``state`` {key: (B, T + 1, …)}, ``task`` {key: (B, T)}.
    """
    jax, jnp = _jax()
    r0 = runs[0]
    for r in runs:
        assert r.cell() == r0.cell(), "a job batches the seeds of one cell"
    T, N, D, m = r0.T, r0.N, r0.D, r0.m
    C = chunk_size(chunk)
    meas, fn = _fns(N, D, m, r0.n0, r0.s, r0.n_s)
    setups = [PS.make_setup(r) for r in runs]
    sets = [CU.sequence(r.curriculum, r.m, r.s, T, r.seed) for r in runs]
    tgs = [PS.targets(su.b, E) for su, E in zip(setups, sets)]
    params = {"U": np.stack([su.U for su in setups]), "sqb": np.stack([np.sqrt(su.b) for su in setups]),
              "pools": np.stack([su.pools for su in setups]).astype(np.int64),
              "lam": np.array([r.lam for r in runs]), "delta0": np.array([r.delta0 for r in runs])}
    params = {k: jnp.asarray(v) for k, v in params.items()}
    state = {"theta": jnp.asarray(np.stack([su.theta0 for su in setups])),
             "a": jnp.asarray(np.stack([su.a0 for su in setups]))}
    first = {k: np.asarray(v) for k, v in meas(state["theta"], state["a"], params["U"], params["sqb"], params["pools"]).items()}
    per = {"gidx": [PS.gate_index(su.pools, E).astype(np.int64) for su, E in zip(setups, sets)],
           "psi": [tg["psi"] for tg in tgs], "inE": [tg["inE"] for tg in tgs], "valid": [np.ones(T) for _ in runs]}
    outs = []
    for ci in range(-(-T // C)):
        lo, hi = ci * C, min((ci + 1) * C, T)
        inputs = {}
        for k, xs in per.items():
            rows = []
            for x in xs:
                x = np.asarray(x[lo:hi])
                if len(x) < C:                                   # padding: not trained, not kept
                    pad = np.zeros((C - len(x),) + x.shape[1:], x.dtype)
                    if k == "gidx":
                        pad[:] = np.asarray(xs[0][0])
                    x = np.concatenate([x, pad])
                rows.append(x)
            inputs[k] = jnp.asarray(np.stack(rows))
        state, rec = fn(state, params, inputs)
        outs.append({k: np.asarray(v)[:, : hi - lo] for k, v in rec.items()})
        if progress is not None:
            progress(hi - lo)
    cat = {k: np.concatenate([o[k] for o in outs], 1) for k in outs[0]}
    st = {k: np.concatenate([np.asarray(first[k])[:, None], cat[k]], 1) for k in PS.STATE_KEYS}
    return {"b": np.stack([su.b for su in setups]), "E": np.stack(sets), "state": st,
            "task": {k: cat[k] for k in PS.TASK_KEYS}}
