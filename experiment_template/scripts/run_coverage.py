"""Elements covered against items seen, simulation against eq. cover.

    python scripts/run_coverage.py                         the config's grid, in-process, NumPy reference
    python scripts/run_coverage.py --backend jax           the JAX kernel on the CPU
    python scripts/run_coverage.py --gpus                  every card of the GPU node
    python scripts/run_coverage.py --m 8 16 --s 3 --seeds 20 --workers 4

Writes, per cell, ``<out>/cells/<cell>.npz`` (the raw records), ``<out>/coverage_<cell>_errors.txt`` with its strip
figures (simulated − theory, one point per seed) and ``<out>/figures/coverage_<cell>.png``.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import _path  # noqa: F401
import common as C

import union_cover as CV
from sscl_core import errors as E
from sscl_core import plotting as P


def check_ages(T: int) -> list:
    """Items-seen values the error table reports: 1, then roughly T/4, T/2, T."""
    return sorted({1, max(1, T // 4), max(1, T // 2), T})


def analyse(res: dict, out: str, figures: bool = True, log=print) -> list:
    r = CV.Run(**res["runs"][0])
    cov = res["task"]["covered"]                                   # (seeds, T)
    t = np.arange(1, r.T + 1)
    th = CV.theory_covered(r.m, r.s, t)
    err = E.Errors(r.label())
    for a in check_ages(r.T):
        err.add("eq. cover", f"elements covered after {a} item{'s' if a > 1 else ''}", th[a - 1], cov[:, a - 1])
    paths = err.save(os.path.join(out, f"coverage_{r.name()}_errors"), log=log, draw=figures)
    if figures:
        mean = cov.mean(0)
        se = cov.std(0, ddof=1) / np.sqrt(len(cov)) if len(cov) > 1 else np.zeros_like(mean)
        fig, ax = E.new_fig()
        E.band(ax, t, mean, se, color=C.COLOR)
        ax.plot(t, th, color="k", ls="--", lw=P.LW_REF)
        ax.set_xlabel("items seen")
        ax.set_ylabel("elements covered")
        paths.append(E.finish(fig, os.path.join(E.fig_dir(out), f"coverage_{r.name()}"), r.label(),
                              f"Mean over {len(cov)} seeds with its ±1 s.e. band; dashed: eq. cover.",
                              handles=[E.line_handle("simulated", C.COLOR), E.line_handle("eq. cover", "k", "--", lw=P.LW_REF)],
                              data={"t": t, "mean": mean, "se": se, "theory": th}))
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_args(ap, "coverage")
    args = ap.parse_args(argv)
    grid = C.load_grid(args)
    t0 = C.banner("run_coverage", args, grid)
    try:
        runs = CV.make_runs(grid, range(int(grid.get("seeds", 10))))
    except ValueError as e:
        raise SystemExit(str(e))
    paths = []
    for name, res in C.run(args, runs).items():
        paths.append(C.save_cell(os.path.join(args.out, "cells", f"{name}.npz"), res))
        paths += analyse(res, args.out, figures=not args.no_figures)
    C.done("run_coverage", t0, paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
