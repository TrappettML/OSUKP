"""What every script of this experiment shares: config and grid flags, the backend, runs → jobs → placement, the
saved cell files, and the banner / timing lines.

Placement goes through ``sscl_core.pool``: ``--gpus`` (one worker process per card, a cell's seeds batched in one
``vmap``), ``--workers n`` CPU processes, or in-process.  ``--backend``: ``jax`` (``jax_kernel``, the seeds of a cell
as one batch; the GPU path), ``numpy`` (the reference, one seed per job), ``auto`` (jax with ``--gpus``, else numpy).
Figures and the error table come from ``sscl_core.errors`` and ``sscl_core.plotting``; no script sets ``rcParams``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from dataclasses import asdict
from typing import Optional, Sequence

import numpy as np

import _path  # noqa: F401

import union_cover as CV
from sscl_core import plotting as P
from sscl_core import pool
from sscl_core.config import load_config

COLOR = P.COLORS["blue"]
GRID_KEYS = ("m", "s", "tasks", "seeds")


def add_args(ap: argparse.ArgumentParser, name: str) -> None:
    """The grid flags, ``--backend`` and the placement flags of ``sscl_core.pool``."""
    ap.add_argument("--config", default=os.path.join(_path.ROOT, "configs", "defaults.py"))
    ap.add_argument("--m", type=int, nargs="+", default=None, help="number of elements")
    ap.add_argument("--s", type=int, nargs="+", default=None, help="elements per item")
    ap.add_argument("--tasks", type=int, default=None, help="items per run")
    ap.add_argument("--seeds", type=int, default=None, help="seeds 0 … n − 1")
    ap.add_argument("--backend", choices=("auto", "jax", "numpy"), default="auto",
                    help="jax: a cell's seeds as one vmap batch (the GPU path); numpy: one seed per job (the reference); "
                         "auto: jax with --gpus, else numpy")
    ap.add_argument("--out", default=os.path.join(_path.ROOT, "results", name))
    ap.add_argument("--no-figures", action="store_true")
    pool.add_args(ap)


def load_grid(args) -> dict:
    """The config with the command-line overrides applied."""
    g = load_config(args.config)
    for k in GRID_KEYS:
        v = getattr(args, k, None)
        if v is not None:
            g[k] = v
    return g


def backend(args) -> str:
    if args.backend != "auto":
        return args.backend
    return "jax" if args.gpus is not None else "numpy"


def placement(args, n_jobs: int) -> dict:
    """``run_jobs`` keyword arguments from ``--gpus/--per-gpu/--workers/--chunk``."""
    if args.gpus is None:
        return {"gpus": None, "workers": int(args.workers or 0), "chunk": args.chunk}
    from sscl_core import gpu
    ids = [int(x) for x in args.gpus if str(x).lstrip("-").isdigit()]
    gpus = ids or gpu.visible_gpus() or list(range(pool.GPU_COUNT))
    per = int(args.per_gpu) if args.per_gpu else min(pool.MAX_PER_GPU, max(1, -(-n_jobs // len(gpus))))
    return {"gpus": gpus, "per_gpu": per, "chunk": args.chunk}


def describe(place: dict, be: str) -> str:
    if place.get("gpus"):
        where = f"GPUs {place['gpus']} × {place['per_gpu']} process(es)/card"
    else:
        w = max(place.get("workers") or 0, 1)
        where = f"{w} CPU process(es)" if w > 1 else "in-process"
    return where + f", {be} backend" + (" (a cell's seeds in one vmap)" if be == "jax" else " (one seed per job)")


def run(args, runs: Sequence, log=print) -> dict:
    """Run every cell of ``runs`` through ``sscl_core.pool``; returns {cell name: merged result}, seeds in order."""
    be = backend(args)
    split = int(args.split or 1)
    if be == "numpy":                                            # one seed per job, so CPU workers share a cell
        split = max(split, len(runs))
    jobs = CV.jobs_of(runs, split)
    place = placement(args, len(jobs))
    log(f"{len(runs)} runs in {len(jobs)} jobs; placement: {describe(place, be)}")
    spec = [(f"{jr[0].name()} seeds {[r.seed for r in jr]}",
             {"runs": [asdict(r) for r in jr], "backend": be, "chunk": args.chunk}, CV.job_cost(jr)) for jr in jobs]
    res = pool.run_jobs("union_cover:run_job", spec, log=log, **place)
    by = {}
    for jr, r in zip(jobs, res):
        by.setdefault(jr[0].name(), []).append(r)
    return {name: merge(parts) for name, parts in by.items()}


def merge(parts: Sequence[dict]) -> dict:
    """Job results of one cell → one result, seeds in increasing order."""
    runs = [r for p in parts for r in p["runs"]]
    order = np.argsort([r["seed"] for r in runs], kind="stable")
    cat = lambda xs: np.concatenate(xs, 0)[order]
    return {"runs": [runs[i] for i in order], "backend": parts[0]["backend"],
            "task": {k: cat([p["task"][k] for p in parts]) for k in CV.TASK_KEYS}}


# ---------------------------------------------------------------------------
# cell files: the raw records of a cell (figures are redrawn from these, never from a rerun)
# ---------------------------------------------------------------------------
def save_cell(path: str, res: dict) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    flat = {"runs": np.array(json.dumps(res["runs"])), "backend": np.array(res["backend"])}
    flat.update({f"task.{k}": v for k, v in res["task"].items()})
    np.savez_compressed(path, **flat)
    return path


def load_cell(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {"runs": json.loads(str(z["runs"])), "backend": str(z["backend"]),
                "task": {k: z[f"task.{k}"] for k in CV.TASK_KEYS}}


def cell_files(d: str, names: Optional[Sequence[str]] = None) -> list:
    if names:
        return [os.path.join(d, "cells", f"{n}.npz") for n in names]
    return sorted(glob.glob(os.path.join(d, "cells", "*.npz")))


# ---------------------------------------------------------------------------
# logs
# ---------------------------------------------------------------------------
def banner(name: str, args, grid: dict, log=print) -> float:
    log(f"== {name} ==")
    log("grid: " + ", ".join(f"{k}={grid.get(k)}" for k in GRID_KEYS))
    return time.time()


def done(name: str, t0: float, paths: Sequence[str], log=print) -> None:
    for p in paths:
        log(f"  wrote {p}")
    log(f"{name}: total {time.time() - t0:.1f} s")
