"""What every script of pool_settling shares: config and grid flags, the backend, runs → jobs → placement, the
saved cell files, figures, and ``Errors``, the equation-against-simulation table that every script prints, saves and
draws.

Every figure is its own file with a single axis: no subplots (``new_fig`` / ``finish``).  Error always means
simulated − theory; in an error figure a point is one seed and a short bar the median of the points beside it.

Placement goes through ``sscl_core.pool``: ``--gpus`` (one worker process per card, a cell's seeds batched in one
``vmap``), ``--workers n`` CPU processes, or in-process.  ``--backend``: ``jax`` (``jax_kernel``, the seeds of a cell
as one batch; the GPU path, and also the faster one on a CPU), ``numpy`` (``pool_settling.simulate``, one seed per
job; the reference), ``auto`` (jax with ``--gpus``, else numpy: the convention of ``muP_experiment/scripts/run_nested.py``).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from typing import Optional, Sequence

import numpy as np
from matplotlib.ticker import FixedLocator

import _path  # noqa: F401

import curricula as CU
import pool_settling as PS
from sscl_core import plotting as P
from sscl_core import pool
from sscl_core.config import load_config

COLOR = P.COLORS["blue"]
GREY = "0.45"
PANEL = (6.4, 3.0)
GRID_KEYS = ("curriculum", "m", "s", "n0", "sigma_b", "sigma0", "delta0", "lam", "tasks", "seeds")


# ---------------------------------------------------------------------------
# flags, config, runs, placement
# ---------------------------------------------------------------------------
def add_args(ap: argparse.ArgumentParser, name: str, curriculum=None, seeds=None) -> None:
    """The grid flags of the README ("Grid flags"), ``--backend`` and the placement flags of ``sscl_core.pool``."""
    ap.add_argument("--config", default=os.path.join(_path.ROOT, "configs", "defaults.py"))
    ap.add_argument("--curriculum", nargs="+", default=curriculum,
                    help=f"{', '.join(CU.CURRICULA)} or their codes {', '.join(CU.ALIASES)}")
    ap.add_argument("--m", type=int, default=None, help="number of elements (= pools)")
    ap.add_argument("--s", type=int, default=None, help="elements per item")
    ap.add_argument("--n0", type=int, nargs="+", default=None, help="units per pool; N = m n0")
    ap.add_argument("--D", type=float, default=None, dest="D_factor", help="input dimension in units of N (default 4)")
    ap.add_argument("--sigma_b", type=float, default=None)
    ap.add_argument("--sigma0", type=float, nargs="+", default=None)
    ap.add_argument("--delta0", type=float, nargs="+", default=None, help="imbalance kept by the projection")
    ap.add_argument("--lam", type=float, nargs="+", default=None, help="learning per task λ (n_s = ⌈λ/0.1⌉)")
    ap.add_argument("--tasks", type=int, default=None, help="trained tasks per run")
    ap.add_argument("--seeds", type=int, default=seeds, help="seeds 0 … n − 1")
    ap.add_argument("--backend", choices=("auto", "jax", "numpy"), default="auto",
                    help="jax: a cell's seeds as one vmap batch (the GPU path); numpy: one seed per job (the reference); "
                         "auto: jax with --gpus, else numpy")
    ap.add_argument("--out", default=os.path.join(_path.ROOT, "results", name))
    pool.add_args(ap)


def load_grid(args) -> dict:
    """The config with the command-line overrides applied."""
    g = load_config(args.config)
    for k in GRID_KEYS + ("D_factor",):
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


def build_runs(args, grid: dict, log=print, **over) -> list:
    grid = dict(grid, **over)
    try:
        runs = PS.make_runs(grid, range(int(grid.get("seeds", 20))))
    except ValueError as err:
        raise SystemExit(str(err))
    seen = set()
    for r in runs:
        if r.cell() not in seen:
            seen.add(r.cell())
            log(f"  {r.label()}: N = {r.N}, n̄ = {r.nbar}, n_s = {r.n_s}, α = {r.alpha:.4f}; "
                + CU.describe(r.curriculum, r.m, r.s, 0))
    return runs


def run(args, runs: Sequence, log=print) -> dict:
    """Run every cell of ``runs`` through ``sscl_core.pool``; returns {cell name: merged result}, seeds in order."""
    be = backend(args)
    split = int(args.split or 1)
    if be == "numpy":                                            # one seed per job, so CPU workers share a cell
        split = max(split, max(len(v) for v in _by_cell(runs).values()))
    jobs = PS.jobs_of(runs, split)
    place = placement(args, len(jobs))
    log(f"{len(runs)} runs in {len(jobs)} jobs; placement: {describe(place, be)}")
    spec = [(f"{PS.Run(**_d(jr[0])).name()} seeds {[r.seed for r in jr]}",
             {"runs": [_d(r) for r in jr], "backend": be, "chunk": args.chunk}, PS.job_cost(jr)) for jr in jobs]
    res = pool.run_jobs("pool_settling:run_job", spec, log=log, **place)
    by = {}
    for jr, r in zip(jobs, res):
        by.setdefault(jr[0].name(), []).append(r)
    return {name: merge(parts) for name, parts in by.items()}


def _d(r) -> dict:
    from dataclasses import asdict
    return asdict(r)


def _by_cell(runs) -> dict:
    by = {}
    for r in runs:
        by.setdefault(r.cell(), []).append(r)
    return by


def merge(parts: Sequence[dict]) -> dict:
    """Job results of one cell → one result, seeds in increasing order."""
    runs = [r for p in parts for r in p["runs"]]
    order = np.argsort([r["seed"] for r in runs], kind="stable")
    cat = lambda xs: np.concatenate(xs, 0)[order]
    return {"runs": [runs[i] for i in order], "backend": parts[0]["backend"],
            "b": cat([p["b"] for p in parts]), "E": cat([p["E"] for p in parts]),
            "state": {k: cat([p["state"][k] for p in parts]) for k in PS.STATE_KEYS},
            "task": {k: cat([p["task"][k] for p in parts]) for k in PS.TASK_KEYS}}


# ---------------------------------------------------------------------------
# cell files: the raw records of a cell (read by make_figures.py)
# ---------------------------------------------------------------------------
def save_cell(path: str, res: dict) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    flat = {"b": res["b"], "E": res["E"], "runs": np.array(json.dumps(res["runs"])), "backend": np.array(res["backend"])}
    flat.update({f"state.{k}": v for k, v in res["state"].items()})
    flat.update({f"task.{k}": v for k, v in res["task"].items()})
    np.savez_compressed(path, **flat)
    return path


def load_cell(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {"runs": json.loads(str(z["runs"])), "backend": str(z["backend"]), "b": z["b"], "E": z["E"],
                "state": {k: z[f"state.{k}"] for k in PS.STATE_KEYS}, "task": {k: z[f"task.{k}"] for k in PS.TASK_KEYS}}


def cell_files(d: str, names: Optional[Sequence[str]] = None) -> list:
    """The cell files ``<d>/cells/<name>.npz`` (all of them, or those of ``names``), sorted."""
    if names:
        return [os.path.join(d, "cells", f"{n}.npz") for n in names]
    return sorted(glob.glob(os.path.join(d, "cells", "*.npz")))


# ---------------------------------------------------------------------------
# titles and logs
# ---------------------------------------------------------------------------
def cell_text(r: PS.Run, curriculum: bool = True) -> str:
    out = (f"m = {r.m}, s = {r.s}, n₀ = {r.n0} (N = {r.N}, D = {r.D}), δ₀ = {r.delta0:g}, λ = {r.lam:g}"
           + (f", σ₀ = {r.sigma0:g}" if r.sigma0 != 1 else "") + (f", σ_b = {r.sigma_b:g}" if r.sigma_b != 0.5 else ""))
    return (f"{CU.CODE[r.curriculum]} {CU.LABEL[r.curriculum]}, " if curriculum else "") + out


def banner(name: str, args, grid: dict, log=print) -> float:
    log(f"== {name} ==")
    log("grid: " + ", ".join(f"{k}={grid.get(k)}" for k in GRID_KEYS + ("D_factor",)))
    return time.time()


def done(t0: float, paths: Sequence[str], log=print) -> None:
    for p in paths:
        log(f"  wrote {p}")
    log(f"wall time {time.time() - t0:.1f}s")


def write_text(path: str, lines: Sequence[str], log=print) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    text = "\n".join(lines)
    log(text)
    with open(path, "w") as fh:
        fh.write(text + "\n")
    return path


# ---------------------------------------------------------------------------
# figures: one axis per file
# ---------------------------------------------------------------------------
def new_fig(panel=PANEL):
    """A figure with one axis (never subplots)."""
    fig, axes = P.grid(1, 1, panel=panel)
    return fig, axes[0, 0]


def glyphs(text: str) -> str:
    """Characters the figure font lacks, as mathtext."""
    for a, b in (("𝒫", r"$\mathcal{P}$"), ("Π", r"$\Pi$"), ("ι", r"$\iota$"), ("n₀", r"$n_0$"), ("σ₀", r"$\sigma_0$"),
                 ("σ_b", r"$\sigma_b$"), ("û", r"$\hat u$"), ("Ω", r"$\Omega$"), ("ε", r"$\varepsilon$")):
        text = text.replace(a, b)
    return text


def wrap_title(fig, title: str) -> str:
    """Break a long title at its commas so it fits the figure (the estimate of ``sscl_core.plotting.title``, which now wraps by itself; kept for callers)."""
    w = fig.get_size_inches()[0]
    width = lambda t: len(t.replace("$", "").replace("\\", "")) * 0.095
    lines = []
    for part in title.split(", "):
        if lines and width(lines[-1] + ", " + part) <= w - 0.3:
            lines[-1] += ", " + part
        else:
            lines.append(part)
    return ",\n".join(lines)


def finish(fig, path: str, title: str = "", caption: str = "", handles=None, data: Optional[dict] = None) -> str:
    """Title, caption, the legend row, save ``<path>.png`` (and ``<path>.npz`` when ``data`` is given)."""
    import warnings
    if title:
        P.title(fig, glyphs(title))
    if caption:
        P.caption(fig, glyphs(caption))
    if handles:
        P.fig_legend(fig, handles=list(handles))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return P.save(fig, path, data)


def line_handle(label: str, color="k", ls="-", marker=None, lw=None):
    from matplotlib.lines import Line2D
    return Line2D([], [], color=color, ls=ls if marker is None or ls != "-" else "none", marker=marker,
                  lw=P.LW_TRACE if lw is None else lw, label=glyphs(label))


def band(ax, x, mean, se, **style):
    """A seed-mean trace with its ±1 s.e. band."""
    ax.plot(x, mean, **style)
    if np.any(se > 0):
        ax.fill_between(x, mean - se, mean + se, color=style.get("color", "k"), alpha=P.ALPHA_BAND, lw=0)


def pool_colors(m: int) -> list:
    import matplotlib.pyplot as plt
    cm = plt.get_cmap("viridis")
    return [cm(0.92 * i / max(m - 1, 1)) for i in range(m)]


def fig_dir(d: str) -> str:
    out = os.path.join(d, "figures")
    os.makedirs(out, exist_ok=True)
    return out


class Errors:
    """The table every script prints, saves and draws: one row per comparison of a simulated number with an equation.

    ``add(eq, what, theory, sim)``: ``eq`` names the equation (its label in the write-up, or the README's item), ``sim``
    a number or the per-seed values, ``theory`` a number or one value per seed.  error = simulated − theory; relative
    where the theory is not zero.  ``save`` writes ``<path>.txt`` and draws the rows (``figures``): one row per
    comparison, one point per seed, a bar at the median.  (The class of ``random_gating/scripts/common.py``.)
    """

    def __init__(self, title: str = ""):
        self.title, self.rows, self.vals = title, [], []

    def add(self, eq: str, what: str, theory, sim, se=None, fig: bool = True) -> None:
        sims = np.atleast_1d(np.asarray(sim, float)).ravel()
        th = np.asarray(theory, float).ravel()
        ths = th if th.size == sims.size else np.full(sims.size, float(np.nanmean(th)) if th.size else np.nan)
        n_ok = int(np.sum(np.isfinite(sims)))
        if n_ok > 1 and se is None:
            se = float(np.nanstd(sims, ddof=1) / np.sqrt(n_ok))
        sim_m = float(np.nanmean(sims)) if n_ok else float("nan")
        th_m = float(np.nanmean(ths)) if np.isfinite(ths).any() else float("nan")
        err = sim_m - th_m
        self.rows.append((eq, what, th_m, sim_m, float("nan") if se is None else float(se), err,
                          err / abs(th_m) if np.isfinite(th_m) and abs(th_m) > 1e-12 else float("nan")))
        self.vals.append({"sim": sims, "theory": ths, "fig": bool(fig)})

    def text(self) -> str:
        w = max([len(r[1]) for r in self.rows] + [8])
        e = max([len(r[0]) for r in self.rows] + [8])
        out = [f"  -- equation against simulation{': ' + self.title if self.title else ''}",
               f"  {'equation':{e}s}  {'quantity':{w}s}  {'theory':>11s}  {'simulated':>11s}  {'(s.e.)':>9s}  {'error':>10s}  {'relative':>8s}"]
        for eq, what, th, sim, se, err, rel in self.rows:
            out.append(f"  {eq:{e}s}  {what:{w}s}  {th:11.5g}  {sim:11.5g}  " + (f"({se:7.2g})" if np.isfinite(se) else " " * 9)
                       + f"  {err:+10.3g}  " + (f"{100 * rel:+7.1f}%" if np.isfinite(rel) else "       –"))
        return "\n".join(out)

    def save(self, path: str, log=print, draw: bool = True) -> list:
        """Print the table, write ``<path>.txt`` and draw it; returns every path written."""
        log(self.text())
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".txt", "w") as fh:
            fh.write(self.text() + "\n")
        return [path + ".txt"] + (self.figures(path) if draw else [])

    def figures(self, path: str) -> list:
        """``<path>_rel.png`` (relative error, %, rows whose theory is not zero) and ``<path>_abs.png`` (rows whose theory
        is zero).  Points: single seeds; bar: their median; dashed: zero."""
        out = []
        idx = [i for i, v in enumerate(self.vals) if v["fig"]]
        for kind in ("rel", "abs"):
            sel = [i for i in idx if (np.all(np.abs(self.vals[i]["theory"]) > 1e-12)) == (kind == "rel")]
            sel = [i for i in sel if np.any(np.isfinite(self.vals[i]["sim"] - self.vals[i]["theory"]))]
            if sel:
                out.append(self._strip(f"{path}_{kind}", sel, kind))
        return out

    def _strip(self, stem: str, idx: list, kind: str) -> str:
        labels = [glyphs(f"{self.rows[i][1]}  [{self.rows[i][0]}]") for i in idx]
        lab_in = min(5.5, 0.065 * max(len(l) for l in labels))
        n = len(idx)
        fig, axes = P.grid(1, 1, panel=(3.6, max(1.2, 0.24 * n + 0.3)), extra_w=lab_in)
        ax = axes[0, 0]
        data = {}
        for j, i in enumerate(idx):
            v = self.vals[i]
            e = v["sim"] - v["theory"]
            if kind == "rel":
                e = 100 * e / np.abs(v["theory"])
            e = e[np.isfinite(e)]
            if j % 2 == 0:
                ax.axhspan(j - 0.5, j + 0.5, color=P.GREY_BURNIN, lw=0, zorder=0)
            off = np.linspace(-0.22, 0.22, len(e)) if len(e) > 1 else np.zeros(len(e))
            ax.plot(e, j + off, "o", color=COLOR, ms=3.2, mew=0, alpha=0.8, zorder=3)
            if len(e):
                med = float(np.median(e))
                ax.plot([med, med], [j - 0.32, j + 0.32], color="k", lw=1.6, zorder=4, solid_capstyle="butt")
            data[f"row{j}"] = e
        ax.axvline(0.0, color="k", ls="--", lw=P.LW_REF, zorder=2)
        ax.yaxis.set_major_locator(FixedLocator(range(n)))
        ax.set_yticklabels(labels, fontsize=P.FS_MIN)
        ax.set_ylim(n - 0.5, -0.5)
        ax.grid(False, axis="y")
        ax.set_xlabel("relative error, simulated − theory (%)" if kind == "rel" else "error, simulated − theory")
        data["labels"] = np.array(labels)
        return finish(fig, stem, self.title or "theory against simulation",
                      "One row per comparison of the error table (same stem, .txt). Points: single seeds; "
                      "bar: their median; dashed: zero, the equation in brackets.", data=data)
