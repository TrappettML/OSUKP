"""teacher_overlap: two tasks whose teachers share o of s elements, learned in turn by the gated two-layer student.

Equations are cited by their labels in
``writing/Derivations/online_set_union_knapsack/online_set_union_knapsack.tex`` (version of December 12, Section ``sec:tasks``): an element is a random latent direction U_e and the teacher of a
task is a sum of the directions of its elements, so it is a function of its element set alone.  No phase and no
frequency enter anywhere.

Setting (Sections ``sec:net``, ``sec:tasks``)
-------------------------------------------
* Elements: m random directions U_e ∈ ℝ^D, drawn once per seed as Gaussian vectors and orthonormalised to
  U_e·U_e'/D = δ_ee' (eq. planes: "a fixed dictionary of m orthonormal directions"), with amplitudes
  b_e ∝ exp(σ_b ζ_e), ζ_e ~ N(0, 1), normalised to mean 1/s.
* Teacher of an element set E (eq. teacher): Θ = Σ_{e∈E} √b_e U_e, coordinates ψ_e = √b_e 1[e ∈ E],
  B = Σ_{e∈E} b_e.  Two teachers overlap by Θ₁·Θ₂/D = Σ_{e∈E₁∩E₂} b_e; the teacher similarity (cosine) is
  ρ = Σ_{e∈E₁∩E₂} b_e / √(B₁B₂), which is o/s when every b_e is equal.
* Student (eq. net): Θ̂ = θᵀκ/n̄, κ = g ⊙ a, with θ ∈ ℝ^{N×D} held explicitly (no order parameters, no JAX).
  Readout a⁽⁰⁾ = ε ⊙ (δ₀ + diag Q⁽⁰⁾)^{1/2}.  Both layers are trained by population gradient descent (eq. pop)
  under clock (ii): n_s steps with hη ā²_t = λ/n_s, ā²_t read at the start of the task, and after every step the
  μP gauge projection restores diag(aaᵀ − Q) = δ₀ on the active units.
* Key-held model (Section ``sec:keyheld``, assumption A1): the same loop with the readout frozen at a⁽⁰⁾; a learned
  task then removes α = 1 − (1 − λ/n_s)^{n_s} of its residual (eq. theta) and moves every other task's residual by
  eq. rmap.  It is run on the same draws and is the theory line of every figure; ``keyheld_closed`` gives its
  closed form at D → ∞.

Gates (one per task)
--------------------
``none``     every unit (n̄ = N): the ungated shared network.
``random``   a uniform set of n̄ = fN units (eq. gate): the write-up's gate, which carries no task information.
``element``  task-informed (Section ``sec:next-gates``, items (a)–(b)): one pool of N/m units per element, the
             units of each pool in a fixed random order (rank r_i = 0, 1, … within the pool, drawn once);
             score √β ζ + √(1 − β) χ with ζ_i = √(3m/s) 1[e(i) ∈ E] (1 − r_i/N_e) (E ζ² ≈ 1) and
             χ ~ N(0, 1), the top n̄ units.  At β = 1 the gate is the first ≈ n̄/s units of the pool of every element
             of the task (ties between pools broken by a fixed per-unit order), the same units for every task that holds
             the element, so shared elements share units and the same task gets the same gate.
"""
from __future__ import annotations

import math

import numpy as np

GATES = ("none", "random", "element")
GATE_LABEL = {"none": "no gate (shared)", "random": "random gate", "element": "element gate"}


def alpha(lam: float, n_s: int) -> float:
    """eq. theta: fraction of its residual a learned task removes in the key-held model."""
    return 1.0 - (1.0 - lam / n_s) ** n_s


def pools(N: int, m: int) -> np.ndarray:
    """Units per element pool: equal sizes, remainder by largest remainder."""
    Ne = np.full(m, N // m)
    Ne[: N - Ne.sum()] += 1
    return Ne


# ---------------------------------------------------------------------------
# setup and teachers
# ---------------------------------------------------------------------------
def make_setup(seed: int, N: int, m: int, s: int, D: int, sigma_b: float, sigma0: float, delta0: float) -> dict:
    """One seed's draws: amplitudes, random directions, θ⁽⁰⁾, a⁽⁰⁾, readout signs, element pools and the element order."""
    rng = np.random.default_rng([seed, 0, N, m, s, D])
    z = np.exp(sigma_b * rng.standard_normal(m))
    b = z / (s * z.mean())                                            # mean 1/s, so E B = 1
    U = np.linalg.qr(rng.standard_normal((D, m)))[0] * math.sqrt(D)   # eq. planes: random, U_e·U_e'/D = δ_ee'
    theta0 = sigma0 * rng.standard_normal((N, D))
    eps = rng.choice(np.array([-1.0, 1.0]), size=N)
    a0 = eps * np.sqrt(delta0 + np.sum(theta0 * theta0, 1) / D)
    Ne = pools(N, m)
    e_of = np.repeat(np.arange(m), Ne)
    rr = np.random.default_rng([seed, 6, N, m])                         # element-gate pool order: its own generator
    pref = np.concatenate([1.0 - rr.permutation(Ne[e]) / Ne[e] for e in range(m)])   # 1 − r_i/N_e
    tie = rr.random(N)                     # fixed tie-break between pools: the same task always gets the same gate
    perm = rng.permutation(m)              # task 1 = perm[:s]; task 2's new elements come from perm[s:]
    return dict(seed=seed, N=N, m=m, s=s, D=D, b=b, U=U, theta0=theta0, a0=a0, eps=eps, e_of=e_of,
                pref=pref, tie=tie, perm=perm)


def teacher(su: dict, E: np.ndarray) -> dict:
    """eq. teacher: Θ = Σ_{e∈E} √b_e U_e; ψ (m,) and B."""
    psi = np.zeros(su["m"])
    psi[E] = np.sqrt(su["b"][E])
    return dict(E=np.sort(E), psi=psi, Theta=su["U"] @ psi, B=float(psi @ psi))


def task_pair(su: dict, o: int) -> tuple[np.ndarray, np.ndarray]:
    """Element sets of task 1 and of the version of task 2 that shares o of them (a random o-subset)."""
    s, perm = su["s"], su["perm"]
    return np.sort(perm[:s]), np.sort(np.concatenate([perm[:o], perm[s:2 * s - o]]))


def similarity(su: dict, E1, E2) -> float:
    """ρ = Θ₁·Θ₂/(|Θ₁||Θ₂|) = Σ_{shared} b_e / √(B₁B₂)."""
    b = su["b"]
    sh = np.intersect1d(E1, E2)
    return float(b[sh].sum() / math.sqrt(b[E1].sum() * b[E2].sum()))


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------
def gate(su: dict, kind: str, E: np.ndarray, nbar: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    """g ∈ {0, 1}^N for a task with element set E (see the module docstring)."""
    N, m, s = su["N"], su["m"], su["s"]
    if kind == "none":
        return np.ones(N)
    if kind == "random":
        g = np.zeros(N)
        g[rng.choice(N, nbar, replace=False)] = 1.0
        return g
    if kind == "element":
        inE = np.isin(su["e_of"], E).astype(float)
        zeta = math.sqrt(3 * m / s) * inE * su["pref"]
        chi = rng.standard_normal(N)
        score = math.sqrt(beta) * zeta + math.sqrt(max(1.0 - beta, 0.0)) * chi
        order = np.lexsort((su["tie"], -score))
        g = np.zeros(N)
        g[order[:nbar]] = 1.0
        return g
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# training (eq. pop, clock (ii), gauge projection) and its key-held model
# ---------------------------------------------------------------------------
def readouts(theta, a, tasks, D):
    """Per task j = (g, teacher): error |Θ̂_j − Θ_j|²/(D B_j) and signal x_j = Θ_j·Θ̂_j/(D B_j) (eq. x)."""
    out = []
    for g, tc in tasks:
        nb = g.sum()
        Th = theta.T @ (g * a) / nb
        r = Th - tc["Theta"]
        out.append((r @ r / D / tc["B"], tc["Theta"] @ Th / D / tc["B"]))
    return out


def project(theta, a, g, delta0, D):
    """μP gauge projection on the active units: a_i² − Q_ii = δ₀ with a_i² Q_ii unchanged (function unchanged)."""
    act = g > 0
    A = a[act] ** 2
    Bq = np.sum(theta[act] ** 2, 1) / D
    AB = A * Bq
    big = 0.5 * (abs(delta0) + np.sqrt(delta0 * delta0 + 4.0 * AB))
    small = np.divide(AB, big, out=np.zeros_like(AB), where=big > 0)
    Ap, Bp = (big, small) if delta0 >= 0 else (small, big)
    fac = np.sqrt(np.divide(Bp, Bq, out=np.ones_like(Bq), where=Bq > 0))
    theta = theta.copy()
    a = a.copy()
    theta[act] *= fac[:, None]
    a[act] = np.sign(a[act]) * np.sqrt(Ap)
    return theta, a


def train_task(theta, a, g, tc, tasks, lam, n_s, D, delta0, key_held):
    """One task: n_s steps of eq. pop under clock (ii).  Returns θ, a and the readouts (n_s + 1, len(tasks), 2)."""
    theta, a = theta.copy(), a.copy()
    nb = g.sum()
    kap = g * a
    he = lam / (n_s * (kap @ kap / nb))                    # hη ā²_t = λ/n_s, ā²_t at the start of the task
    rec = [readouts(theta, a, tasks, D)]
    for _ in range(n_s):
        kap = g * a
        r = theta.T @ kap / nb - tc["Theta"]
        if key_held:
            theta -= he * np.outer(kap, r)
        else:
            da = -he * g * (theta @ r) / D
            theta -= he * np.outer(kap, r)
            a = a + da
            theta, a = project(theta, a, g, delta0, D)
        rec.append(readouts(theta, a, tasks, D))
    return theta, a, np.array(rec)


def keyheld_closed(al: float, O12: float, O21: float, B1: float, B2: float, c12: float, perp: float) -> dict:
    """Closed form of the key-held model at D → ∞ (R(0) = 0, Q⊥(0) = σ₀²I), task 1 then task 2, both learned.

    O_jt = κ_j·κ_t/|κ_t|² (eq. gate), c12 = Θ₁·Θ₂/D, perp = σ₀⁴/n̄ (the untrained output, |Θ̂⊥|²/D).  By eq. rmap,
    after task 1: ψ̂₁ = αψ₁, ψ̂₂ = αO₂₁ψ₁; after task 2: ψ̂₁ += αO₁₂(ψ₂ − ψ̂₂), ψ̂₂ += α(ψ₂ − ψ̂₂); and the
    part outside the element directions shrinks as θ⊥ ← (I − αΠ_t)θ⊥.  Keys of equal norm: O₁₂ = O₂₁ = O.
    Returns errors E and signals x of both tasks at the start, at the switch and at the end.
    """
    O = math.sqrt(max(O12 * O21, 0.0))
    c = 1 - al + al * al * O * O
    sig = {  # (coefficient of ψ₁, coefficient of ψ₂) in ψ̂_j
        ("1", 0): (0.0, 0.0), ("2", 0): (0.0, 0.0),
        ("1", 1): (al, 0.0), ("2", 1): (al * O21, 0.0),
        ("1", 2): (al - al * al * O12 * O21, al * O12), ("2", 2): (al * O21 - al * al * O21, al),
    }
    perp_f = {("1", 0): 1.0, ("2", 0): 1.0,
              ("1", 1): (1 - al) ** 2,                       # P₁κ̂₁ = (1 − α)κ̂₁
              ("2", 1): 1 - al * (2 - al) * O * O,           # P₁κ̂₂ = κ̂₂ − αOκ̂₁
              ("1", 2): c * c + al * al * O * O - 2 * c * al * O * O,   # P₁P₂κ̂₁ = cκ̂₁ − αOκ̂₂
              ("2", 2): (1 - al) ** 2 * (1 - al * (2 - al) * O * O)}    # P₁P₂κ̂₂ = (1 − α)(κ̂₂ − αOκ̂₁)
    out = {}
    for j, B in (("1", B1), ("2", B2)):
        for k in (0, 1, 2):
            p1, p2 = sig[(j, k)]
            # ψ̂_j·ψ_j and |ψ̂_j|² in terms of B₁, B₂, c12
            dot = p1 * (B1 if j == "1" else c12) + p2 * (c12 if j == "1" else B2)
            nrm = p1 * p1 * B1 + p2 * p2 * B2 + 2 * p1 * p2 * c12
            out[f"E{j}_{k}"] = (B - 2 * dot + nrm + perp * perp_f[(j, k)]) / B
            out[f"x{j}_{k}"] = dot / B
    return out
