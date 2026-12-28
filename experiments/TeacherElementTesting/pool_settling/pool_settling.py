"""pool_settling: setup, one trained task, the per-pool measurements and the ledger maps Π_K (NumPy; the CPU path).

Equations are cited by their labels in
``writing/Derivations/online_set_union_knapsack/online_set_union_knapsack.tex`` (version of December 15, Section
``sec:elgate``).  Notation is the write-up's: m elements, s per item, pools p_e of n₀ units, gate
g_t = Σ_{e∈E_t} p_e, n̄ = s n₀, effective weights Ω = diag(a)θ, pool map û_e = Ωᵀp_e/n̄ and
Y_{e'e} = û_{e'}·U_e/(D√b_e), what pool e' holds of element e.

The student
-----------
Explicit weights θ ∈ ℝ^{N×D}, a ∈ ℝ^N (eq. net), N = m n₀: m disjoint pools of n₀ units, fixed for the run, every
element held from the start (no load, no release).  A task is n_s = ⌈λ/0.1⌉ population steps of eq. pop on both
layers with hη ā²_t = λ/n_s (ā²_t at the start of the task, clock (ii)), each followed by the balance projection to
diag(aaᵀ − Q) = δ₀ on the active units; every task is trained, every unit of the gate is plastic.

Where things run
----------------
* This module: the setup, the reference step and the measurements, one run at a time in NumPy (``simulate``).
  ``literal=True`` applies eq. pop to all N rows with the gate as a mask; the default trains the gate's rows only,
  which is the same thing by fact (iii) of Section sec:dict (``tests/test_kernel.py``).
* ``jax_kernel``: the same computation in JAX, ``vmap``'d over the seeds of a cell (the GPU path).
* ``run_job`` is the job function of ``sscl_core.pool`` for both (``backend``).

Records
-------
After every task k = 0 … T (k = 0 is the start), for every pool e, ``STATE_KEYS``:
``K`` (m, m) the error coordinates K_{ee'} = Δ_e·U_{e'}/D, with Δ_e = û_e − √b_e U_e; ``G`` (m, m) its Gram matrix
ΔΔᵀ/D; ``off`` |Δ_e^⊥|²/D, the part outside the span of the elements; ``un2`` |û_e|²/D; ``A`` A_e = Σ_{i∈p_e} a_i²;
``cos`` (m, n₀) cos(Ω_i, U_e) for the units i of p_e.  For every task k = 1 … T, ``TASK_KEYS``: the loss on arrival
and after (eq. loss), ā²_t, the largest |Θ̂_t − Σ_{e∈E_t}û_e| after the task (eq. elgate) and the largest change of
an effective weight outside the gate (fact (iii)).  ``analysis.derive`` turns them into the README's quantities.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Optional, Sequence

import numpy as np

import curricula as CU

STATE_KEYS = ("K", "G", "off", "un2", "A", "cos")
TASK_KEYS = ("L_before", "L_after", "abar2", "sum_id", "dOm_out")
EPS = (1e-1, 1e-2, 1e-3)
SNAPSHOTS = (1, 5, 10, 20, 50, 100, 400)


# ---------------------------------------------------------------------------
# training constants (Section sec:net)
# ---------------------------------------------------------------------------
def n_steps(lam: float, contraction: float = 0.1) -> int:
    """Steps per task of clock (ii): n_s = ⌈λ / 0.1⌉."""
    return max(1, int(math.ceil(lam / contraction - 1e-12)))


def alpha(lam: float, ns: Optional[int] = None) -> float:
    """eq. theta: the fraction of its residual a task removes when only the hidden layer moves, 1 − (1 − λ/n_s)^{n_s}."""
    ns = n_steps(lam) if ns is None else int(ns)
    return 1.0 - (1.0 - lam / ns) ** ns


def rate_bound(m: int, s: int) -> float:
    """eq. poolrate: the factor 1 − (m − s)/(m(m − 1)) per trained task on the mean pool error (equal write)."""
    return 1.0 - (m - s) / (m * (m - 1.0))


def efold_bound(m: int, s: int) -> float:
    """Tasks per e-fold of the bound of eq. poolrate as the README tabulates it, m(m − 1)/(m − s)."""
    return m * (m - 1.0) / (m - s)


def tasks_to(m: int, s: int, level: float) -> float:
    """Tasks for the bound of eq. poolrate to fall to ``level`` of its starting value, ln(level)/ln(factor) (the
    README's table rounds it: 49 and 74 at (8, 3))."""
    return math.log(level) / math.log(rate_bound(m, s))


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Run:
    """One run: a curriculum at (m, s, n₀, D, σ_b, σ₀, δ₀, λ) for one seed.  Hashable, picklable."""
    seed: int
    curriculum: str = "random"
    m: int = 8
    s: int = 3
    n0: int = 25
    D_factor: float = 4.0               # D = round(D_factor · N)
    sigma_b: float = 0.5
    sigma0: float = 1.0
    delta0: float = 0.0
    lam: float = 4.0
    T: int = 400                         # trained tasks
    pop_contraction: float = 0.1         # hη ā² per step = λ/n_s, n_s = ⌈λ/0.1⌉

    @property
    def N(self) -> int:
        return self.m * self.n0

    @property
    def D(self) -> int:
        return max(self.m, int(round(self.D_factor * self.N)))

    @property
    def nbar(self) -> int:
        """eq. elgate: n̄ = s n₀, the size of a full gate."""
        return self.s * self.n0

    @property
    def n_s(self) -> int:
        return n_steps(self.lam, self.pop_contraction)

    @property
    def alpha(self) -> float:
        return alpha(self.lam, self.n_s)

    def cell(self) -> tuple:
        d = asdict(self)
        d.pop("seed")
        return tuple(sorted(d.items()))

    def label(self) -> str:
        return (f"{CU.CODE[self.curriculum]} {self.curriculum} m={self.m} s={self.s} n0={self.n0} N={self.N} D={self.D} "
                f"δ0={self.delta0:g} λ={self.lam:g} σ0={self.sigma0:g} σb={self.sigma_b:g} T={self.T}")

    def name(self) -> str:
        """File stem of the cell: ``random_m8_s3_n25_d0_lam4`` (+ ``_sig0.1``, ``_sb0``, ``_D2`` when not the default)."""
        out = f"{self.curriculum}_m{self.m}_s{self.s}_n{self.n0}_d{self.delta0:g}_lam{self.lam:g}"
        if self.sigma0 != 1.0:
            out += f"_sig{self.sigma0:g}"
        if self.sigma_b != 0.5:
            out += f"_sb{self.sigma_b:g}"
        if self.D_factor != 4.0:
            out += f"_D{self.D_factor:g}"
        return out


def make_runs(grid: dict, seeds: Sequence[int]) -> list[Run]:
    """Every run of a grid: ``curriculum``, ``ms`` (pairs) or ``m`` × ``s``, ``n0``, ``delta0``, ``lam``, ``sigma0``
    may be lists; the rest are scalars."""
    L = lambda x: list(x) if isinstance(x, (list, tuple)) else [x]
    ms = grid.get("ms") or [(m, s) for m in L(grid["m"]) for s in L(grid["s"])]
    runs = []
    for cur in L(grid.get("curriculum", "random")):
        for m, s in ms:
            for n0 in L(grid.get("n0", 25)):
                for d0 in L(grid.get("delta0", 0.0)):
                    for lam in L(grid.get("lam", 4.0)):
                        for sg in L(grid.get("sigma0", 1.0)):
                            base = Run(seed=0, curriculum=CU.canonical(cur), m=int(m), s=int(s), n0=int(n0),
                                       D_factor=float(grid.get("D_factor", 4.0)), sigma_b=float(grid.get("sigma_b", 0.5)),
                                       sigma0=float(sg), delta0=float(d0), lam=float(lam), T=int(grid.get("tasks", 400)),
                                       pop_contraction=float(grid.get("pop_contraction", 0.1)))
                            CU.check(base.curriculum, base.m, base.s)
                            runs += [replace(base, seed=int(sd)) for sd in seeds]
    return runs


def jobs_of(runs: Sequence[Run], split: int = 1) -> list[list[Run]]:
    """One job per cell, its seeds batched; ``split`` cuts each cell's seeds into that many jobs."""
    by = {}
    for r in runs:
        by.setdefault(r.cell(), []).append(r)
    out = []
    for rs in by.values():
        k = max(1, min(int(split), len(rs)))
        out += [rs[i::k] for i in range(k)]
    return out


def job_cost(runs: Sequence[Run]) -> float:
    r = runs[0]
    return len(runs) * r.T * (r.n_s * r.nbar * r.D + r.N * r.D)


# ---------------------------------------------------------------------------
# setup (Section sec:tasks; eq. elgate)
# ---------------------------------------------------------------------------
@dataclass
class Setup:
    """Per-seed draws: squared amplitudes b (m,), directions U (D, m) with UᵀU/D = I, θ⁽⁰⁾ (N, D), readout signs ε
    and a⁽⁰⁾ (N,), and the pools (m, n₀) of unit indices.  The same for every curriculum, δ₀ and λ of a seed."""
    b: np.ndarray
    U: np.ndarray
    theta0: np.ndarray
    eps: np.ndarray
    a0: np.ndarray
    pools: np.ndarray


def make_setup(run: Run) -> Setup:
    """eq. be: b_e = (m/s) e^{σ_b ζ_e}/Σ e^{σ_b ζ}; eq. planes: U orthonormalized and scaled by √D; θ⁽⁰⁾ ~ N(0, σ₀²);
    a⁽⁰⁾ = ε ⊙ (δ₀ + diag Q⁽⁰⁾)^{1/2} (Section sec:net); m disjoint pools of n₀ units, a random partition of the N
    units (eq. elgate)."""
    m, s, N, D = run.m, run.s, run.N, run.D
    rng = np.random.default_rng([int(run.seed), 0, m, s, run.n0, D])
    z = np.exp(run.sigma_b * rng.standard_normal(m))
    b = (m / s) * z / z.sum()
    U = np.linalg.qr(rng.standard_normal((D, m)))[0] * math.sqrt(D)
    theta0 = run.sigma0 * rng.standard_normal((N, D))
    eps = rng.choice(np.array([-1.0, 1.0]), size=N)
    a0 = eps * np.sqrt(run.delta0 + np.einsum("ij,ij->i", theta0, theta0) / D)
    pools = np.random.default_rng([int(run.seed), 5, m, run.n0]).permutation(N).reshape(m, run.n0)
    return Setup(b, U, theta0, eps, a0, pools)


def targets(b: np.ndarray, sets: np.ndarray) -> dict:
    """eq. teacher: ψ_te = √b_e ι_te, B_t = Σ_{e∈E_t} b_e, for the element sets ``sets`` (T, s)."""
    inE = CU.membership(sets, len(b))
    return {"inE": inE, "psi": np.sqrt(b)[None, :] * inE, "B": inE @ b}


def gate_index(pools: np.ndarray, sets: np.ndarray) -> np.ndarray:
    """(T, n̄): the units of g_t = Σ_{e∈E_t} p_e (eq. elgate), pool by pool in the order of E_t."""
    return np.asarray(pools)[np.asarray(sets)].reshape(len(sets), -1)


# ---------------------------------------------------------------------------
# one task (eq. pop, clock (ii), the balance projection)
# ---------------------------------------------------------------------------
def project(theta: np.ndarray, a: np.ndarray, g: np.ndarray, delta0: float) -> tuple[np.ndarray, np.ndarray]:
    """The balance projection on the active units: a_i² − |θ_i|²/D = δ₀ with a_i²|θ_i|² unchanged, so Ω is unchanged
    (fact (ii) of Section sec:dict)."""
    D = theta.shape[1]
    act = g > 0
    A = a[act] ** 2
    Bq = np.einsum("ij,ij->i", theta[act], theta[act]) / D
    AB = A * Bq
    big = 0.5 * (abs(delta0) + np.sqrt(delta0 * delta0 + 4.0 * AB))
    small = np.divide(AB, big, out=np.zeros_like(AB), where=big > 0)
    Ap, Bp = (big, small) if delta0 >= 0 else (small, big)
    fac = np.sqrt(np.divide(Bp, Bq, out=np.ones_like(Bq), where=Bq > 0))
    theta, a = theta.copy(), a.copy()
    theta[act] *= fac[:, None]
    a[act] = np.sign(a[act]) * np.sqrt(Ap)
    return theta, a


def train_task(theta: np.ndarray, a: np.ndarray, g: np.ndarray, Theta: np.ndarray, lam: float, n_s: int,
               delta0: float, nbar: float) -> tuple[np.ndarray, np.ndarray]:
    """One trained task: n_s steps of eq. pop with the gate ``g`` ∈ {0, 1}^N as a mask, hη ā²_t = λ/n_s with ā²_t
    at the start, each step followed by ``project``.  Rows outside the gate are not changed (κ_i = g_i a_i = 0)."""
    D = theta.shape[1]
    kap = g * a
    he = lam / (n_s * (kap @ kap / nbar))
    for _ in range(n_s):
        kap = g * a
        r = theta.T @ kap / nbar - Theta
        da = -he * g * (theta @ r) / D
        theta = theta - he * np.outer(kap, r)
        a = a + da
        theta, a = project(theta, a, g, delta0)
    return theta, a


def loss(theta: np.ndarray, a: np.ndarray, gidx: np.ndarray, Theta: np.ndarray, nbar: float) -> tuple[float, np.ndarray]:
    """eq. loss through the gate ``gidx``: L_t = |Θ̂_t − Θ_t|²/(2D), and Θ̂_t = θᵀ(g ⊙ a)/n̄ (eq. net)."""
    Th = theta[gidx].T @ a[gidx] / nbar
    r = Th - Theta
    return float(r @ r / (2 * len(r))), Th


# ---------------------------------------------------------------------------
# the per-pool measurements (README, "What is measured")
# ---------------------------------------------------------------------------
def pool_maps(theta: np.ndarray, a: np.ndarray, pools: np.ndarray, nbar: float) -> np.ndarray:
    """eq. elgate: the pool maps û_e = Ωᵀp_e/n̄ = Σ_{i∈p_e} a_iθ_i/n̄, (m, D)."""
    return np.einsum("en,end->ed", a[pools], theta[pools]) / nbar


def measure(theta: np.ndarray, a: np.ndarray, U: np.ndarray, b: np.ndarray, pools: np.ndarray, nbar: float) -> dict:
    """The records ``STATE_KEYS`` of one state (see the module docstring), plus ``uh`` the pool maps."""
    D = theta.shape[1]
    ap, thp = a[pools], theta[pools]
    uh = np.einsum("en,end->ed", ap, thp) / nbar
    Delta = uh - (U * np.sqrt(b)[None, :]).T
    K = Delta @ U / D
    perp = Delta - K @ U.T
    proj = np.einsum("end,de->en", thp, U)                                    # θ_i·U_e for the units of p_e
    cos = np.sign(ap) * proj / (np.sqrt(np.einsum("end,end->en", thp, thp)) * math.sqrt(D))
    return {"K": K, "G": Delta @ Delta.T / D, "off": np.einsum("ed,ed->e", perp, perp) / D,
            "un2": np.einsum("ed,ed->e", uh, uh) / D, "A": np.sum(ap * ap, 1), "cos": cos, "uh": uh}


def simulate(run: Run, literal: bool = False, progress=None, setup: Optional[Setup] = None,
             sets: Optional[np.ndarray] = None) -> dict:
    """One run of T trained tasks from the start (NumPy).

    Returns ``b`` (m,), ``E`` (T, s), ``state`` {key: (T + 1, …)} for ``STATE_KEYS`` and ``task`` {key: (T,)} for
    ``TASK_KEYS``.  ``literal``: eq. pop on all N rows with the gate as a mask (slower; the default trains the gate's
    rows, which is the same by fact (iii)).
    """
    su = setup or make_setup(run)
    E = CU.sequence(run.curriculum, run.m, run.s, run.T, run.seed) if sets is None else np.asarray(sets, int)
    tg = targets(su.b, E)
    G = gate_index(su.pools, E)
    nbar = run.nbar
    theta, a = su.theta0.copy(), su.a0.copy()
    state = {k: [] for k in STATE_KEYS}
    task = {k: np.zeros(len(E)) for k in TASK_KEYS}

    def push(meas):
        for k in STATE_KEYS:
            state[k].append(meas[k])

    push(measure(theta, a, su.U, su.b, su.pools, nbar))
    for t in range(len(E)):
        gidx, Theta = G[t], su.U @ tg["psi"][t]
        out = np.ones(run.N, bool)
        out[gidx] = False
        Om0 = a[out, None] * theta[out]
        task["L_before"][t] = loss(theta, a, gidx, Theta, nbar)[0]
        task["abar2"][t] = a[gidx] @ a[gidx] / nbar
        if literal:
            g = (~out).astype(float)
            theta, a = train_task(theta, a, g, Theta, run.lam, run.n_s, run.delta0, nbar)
        else:
            th, ag = train_task(theta[gidx], a[gidx], np.ones(len(gidx)), Theta, run.lam, run.n_s, run.delta0, nbar)
            theta[gidx], a[gidx] = th, ag
        task["dOm_out"][t] = float(np.max(np.abs(a[out, None] * theta[out] - Om0))) if out.any() else 0.0
        task["L_after"][t], Th = loss(theta, a, gidx, Theta, nbar)
        meas = measure(theta, a, su.U, su.b, su.pools, nbar)
        task["sum_id"][t] = float(np.max(np.abs(Th - tg["inE"][t] @ meas["uh"])))
        push(meas)
        if progress is not None:
            progress(1)
    return {"b": su.b, "E": E, "state": {k: np.array(v) for k, v in state.items()}, "task": task}


# ---------------------------------------------------------------------------
# the ledger maps Π_K (README (b)–(d))
# ---------------------------------------------------------------------------
def ledger_maps(sets: np.ndarray, m: int, alpha_: float = 1.0, A: Optional[np.ndarray] = None) -> np.ndarray:
    """(T + 1, m, m): Π_0 = I and Π_k = P_k Π_{k−1}, from the element sets alone (and A, if given).

    P_k = I − α w ιᵀ with ι the membership vector of task k and w = ι/s (eq. (proj), the equal write: an orthogonal
    projection at α = 1), or, with ``A`` (≥ T, m) the A_e at the start of every task (row k − 1 for task k),
    w = A ⊙ ι/(ιᵀAι) (README (d): the oblique projection of the write ∝ a_i²).  ``alpha_`` < 1 keeps the leftover of
    eq. theta: a task removes the fraction α of its residual, its pools share it in proportion to w.
    """
    sets = np.asarray(sets, int)
    M = CU.membership(sets, m)
    Pi = np.empty((len(sets) + 1, m, m))
    Pi[0] = np.eye(m)
    for k, io in enumerate(M, start=1):
        w = io / io.sum() if A is None else A[k - 1] * io / np.dot(A[k - 1], io)
        Pi[k] = Pi[k - 1] - alpha_ * np.outer(w, io @ Pi[k - 1])
    return Pi


def predict(Pi: np.ndarray, C0: np.ndarray, b: np.ndarray) -> np.ndarray:
    """README (c): 𝒫_e^pred(K) = [Π_K C₀ Π_Kᵀ]_ee / b_e, (T + 1, m).  ``C0`` is the Gram matrix ΔΔᵀ/D of the
    starting error (its diagonal the starting error of each pool; the rest is O(D^{−1/2}))."""
    return np.einsum("kij,jl,kil->ki", Pi, C0, Pi) / np.asarray(b)[None, :]


# ---------------------------------------------------------------------------
# job function (run by sscl_core.pool)
# ---------------------------------------------------------------------------
BACKENDS = ("numpy", "jax")


def stack(sims: Sequence[dict]) -> dict:
    """Per-seed results of ``simulate`` → one dict with a leading seed axis."""
    return {"b": np.stack([s["b"] for s in sims]), "E": np.stack([s["E"] for s in sims]),
            "state": {k: np.stack([s["state"][k] for s in sims]) for k in STATE_KEYS},
            "task": {k: np.stack([s["task"][k] for s in sims]) for k in TASK_KEYS}}


def run_job(runs: list, backend: str = "numpy", chunk: Optional[int] = None) -> dict:
    """One job: runs of one cell.  ``numpy``: one run after another (this module); ``jax``: the seeds as one ``vmap``
    batch on the device (``jax_kernel``).  The result holds NumPy arrays only, with a leading seed axis."""
    from sscl_core import pool
    runs = [r if isinstance(r, Run) else Run(**r) for r in runs]
    if backend == "jax":
        import jax_kernel as JK
        prog = pool.Progress(runs[0].T, "task")
        sim = JK.simulate_batch(runs, chunk=chunk, progress=prog.add)
    elif backend == "numpy":
        prog = pool.Progress(runs[0].T * len(runs), "task")
        sim = stack([simulate(r, progress=prog.add) for r in runs])
    else:
        raise ValueError(f"backend {backend!r}: {BACKENDS}")
    return {"runs": [asdict(r) for r in runs], "backend": backend, **sim}
