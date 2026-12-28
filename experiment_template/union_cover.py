"""Template experiment: elements covered by a stream of random items (the union the knapsack pays for).

A stream of ``T`` items, each ``s`` distinct elements out of ``m`` drawn uniformly.  After ``t`` items the union
holds ``U_t`` elements; its mean is eq. cover,

    E[U_t] = m (1 − (1 − s/m)^t).

This module is the NumPy reference and the job function; ``jax_kernel.py`` is the same computation batched over the
seeds of a cell.  It exists to show the layout every experiment follows (``CONVENTIONS.md``): draws on the host, a
NumPy reference, a JAX kernel held equal to it by a test, jobs placed by ``sscl_core.pool``, an error table against
the equation.  Replace it with the experiment's model.

The module is not called ``coverage``: that name would shadow the package ``pytest --cov`` imports.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Optional, Sequence

import numpy as np

TASK_KEYS = ("covered",)                 # per-task records, each (T,) per seed


@dataclass(frozen=True)
class Run:
    """One seed of one cell.  Everything a kernel needs; plain numbers, so it pickles and prints."""
    seed: int
    m: int = 8
    s: int = 3
    T: int = 40

    def cell(self) -> tuple:
        return (self.m, self.s, self.T)

    def name(self) -> str:
        """File stem of the cell."""
        return f"m{self.m}_s{self.s}_T{self.T}"

    def label(self) -> str:
        return f"m = {self.m}, s = {self.s}, T = {self.T}"

    def rng_seed(self) -> int:
        """Independent stream per (cell, seed): no two runs share draws.  The prefix is part of every result: keep it."""
        h = hashlib.sha256(f"coverage|{self.name()}|{self.seed}".encode()).digest()
        return int.from_bytes(h[:8], "little")


def make_runs(grid: dict, seeds: Sequence[int]) -> list:
    """The runs of a grid ``{m, s, tasks}`` (scalars or lists), cells in grid order, seeds inside."""
    as_list = lambda v: list(v) if isinstance(v, (list, tuple)) else [v]
    runs = []
    for m in as_list(grid.get("m", 8)):
        for s in as_list(grid.get("s", 3)):
            if not 1 <= int(s) <= int(m):
                raise ValueError(f"s = {s} must be in 1 … m = {m}")
            runs += [Run(seed=int(k), m=int(m), s=int(s), T=int(grid.get("tasks", 40))) for k in seeds]
    return runs


def make_setup(r: Run) -> dict:
    """Every random draw of a run, on the host, so each backend reads the same numbers."""
    rng = np.random.default_rng(r.rng_seed())
    items = np.stack([rng.choice(r.m, size=r.s, replace=False) for _ in range(r.T)])
    return {"items": items.astype(np.int64)}                     # (T, s) element indices


def simulate(r: Run, progress=None) -> dict:
    """The NumPy reference: one run, a plain loop over tasks."""
    items = make_setup(r)["items"]
    held = np.zeros(r.m, dtype=np.float64)
    covered = np.empty(r.T, dtype=np.float64)
    for t in range(r.T):
        held[items[t]] = 1.0
        covered[t] = held.sum()
        if progress:
            progress(1)
    return {"task": {"covered": covered}}


def theory_covered(m: int, s: int, t) -> np.ndarray:
    """eq. cover: mean number of elements in the union after ``t`` items."""
    return m * (1.0 - (1.0 - s / m) ** np.asarray(t, dtype=np.float64))


# ---------------------------------------------------------------------------
# jobs (run by sscl_core.pool)
# ---------------------------------------------------------------------------
BACKENDS = ("numpy", "jax")


def stack(sims: Sequence[dict]) -> dict:
    """Per-seed results of ``simulate`` → one dict with a leading seed axis."""
    return {"task": {k: np.stack([s["task"][k] for s in sims]) for k in TASK_KEYS}}


def jobs_of(runs: Sequence[Run], split: int = 1) -> list:
    """Jobs: the runs of a cell together (one ``vmap`` batch), cut into ``split`` pieces."""
    by = {}
    for r in runs:
        by.setdefault(r.cell(), []).append(r)
    jobs = []
    for rs in by.values():
        k = max(1, min(int(split), len(rs)))
        size = -(-len(rs) // k)
        jobs += [rs[i:i + size] for i in range(0, len(rs), size)]
    return jobs


def job_cost(runs: Sequence[Run]) -> float:
    """Relative device time of a job (orders the queue, balances the cards)."""
    return float(len(runs) * runs[0].T * runs[0].m)


def state_bytes(r: Run, T: int) -> float:
    """Device bytes of one run's state (float64), for ``sscl_core.pool.plan``."""
    return 8.0 * (r.m + T * r.s)


def run_job(runs: list, backend: str = "numpy", chunk: Optional[int] = None) -> dict:
    """One job: runs of one cell.  ``numpy``: one run after another; ``jax``: the seeds as one ``vmap`` batch on the
    device (``jax_kernel``).  The result holds NumPy arrays only, with a leading seed axis."""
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
