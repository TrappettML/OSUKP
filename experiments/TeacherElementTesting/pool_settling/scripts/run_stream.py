"""Parts A and B (README, "Parts"): train every task of a curriculum from the start, measure every pool after every
task, and compare with the ledger-only prediction Π_K (README (c), (d)) and the bound of eq. poolrate.

Part A is ``--curriculum random`` at the defaults; Part B is the curricula B1–B6 (``one blocks tied minimal chain
random``; ``blocks`` needs s | m, e.g. ``--m 6 --s 3``), every one for the same number of tasks so that only the
element sets differ.  For every cell (curriculum × grid point) the script writes

* ``<out>/cells/<cell>.npz``: the raw records of every seed (read back by ``make_figures.py``);
* ``<out>/checks_<cell>_errors.txt`` and its figures: the README's checks, one row per comparison (identity of eq.
  elgate, fact (iii) of Section sec:dict, the realized fraction against α of eq. theta, 𝒫_e against 𝒫_e^pred with
  A = I and with the measured A, the decay rate against eq. poolrate (random stream only), the B1 loss, and the loss on arrival over tasks
  31–100 against Section sec:check);
* ``<out>/checks_<cell>_measured.txt``: what is measured with no equation (settling times in the three units,
  tasks per e-fold, the loss on arrival in bins);

and then runs ``make_figures.py`` on its cells (``--no-figures`` skips it).

    python scripts/run_stream.py                                   # Part A at the defaults (numpy, in-process)
    python scripts/run_stream.py --backend jax                     # the same, seeds batched (faster on a CPU too)
    python scripts/run_stream.py --curriculum one tied minimal chain random --gpus
    python scripts/run_stream.py --curriculum blocks random --m 6 --s 3 --gpus
    python scripts/run_stream.py --delta0 100 --gpus               # check 2: the equal write is exact
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import _path  # noqa: F401
import common as C

import analysis as AN
import curricula as CU
import pool_settling as PS

FLOOR = 1e-8                    # relative errors of 𝒫_e are taken where 𝒫_e^pred > FLOOR
BINS = ((0, 10), (10, 30), (30, 100), (100, 300), (300, None))
WRITEUP_31_100 = 5e-3          # Section sec:check: the loss on arrival over its value, tasks 31–100


def checks(d: dict, res: dict, stem: str, log=print) -> list:
    """The error table and the measured numbers of one cell; returns the paths written."""
    r = d["run"]
    P, pred = d["P"], d["pred"]
    E = C.Errors(C.cell_text(r))
    tk = res["task"]
    E.add("eq. elgate", "largest |Θ̂_t − Σ_{e∈E_t} û_e| over tasks (identity)", 0.0, tk["sum_id"].max(1))
    E.add("Section sec:dict (iii)", "largest change of Ω outside the gate over tasks", 0.0, tk["dOm_out"].max(1))
    E.add("eq. theta", "realized fraction 1 − √(L_after/L_before), mean over tasks (α: reference)", d["alpha"],
          np.nanmean(d["realized"], 1))
    E.add("eq. theta", "realized fraction, smallest over tasks (α: reference)", d["alpha"], np.nanmin(d["realized"], 1))
    for key, lab in (("I", "A = I"), ("A", "measured A")):
        rel = np.abs(AN.rel_error(P, pred[key], FLOOR)).reshape(len(P), -1)
        eq = f"README ({'c' if key == 'I' else 'd'}), {lab}"
        E.add(eq, f"|𝒫_e/𝒫_e^pred − 1| where 𝒫^pred > {FLOOR:g}, median over pools and tasks", 0.0, np.nanmedian(rel, 1))
        E.add(eq, f"|𝒫_e/𝒫_e^pred − 1| where 𝒫^pred > {FLOOR:g}, largest over pools and tasks", 0.0, np.nanmax(rel, 1))
        E.add(eq, "mean over pools of 𝒫_e at the last task", pred[key][:, -1].mean(1), P[:, -1].mean(1))
    if np.isfinite(d["factor"]).any():
        if r.curriculum == "random":                                # the bound is for uniform s-subsets only
            E.add("eq. poolrate", "decay factor per task of Σ_e b_e𝒫_e (a bound: error ≤ 0)", PS.rate_bound(r.m, r.s),
                  d["factor"])
        E.add("README (c), A = I", "decay factor per task of Σ_e b_e𝒫_e", d["factor_I"], d["factor"])
        E.add("README (d), measured A", "decay factor per task of Σ_e b_e𝒫_e", d["factor_A"], d["factor"])
    if r.curriculum == "one":
        E.add("README check 3 (B1)", "loss of the trained item after the last task / its value", 0.0, d["after"][:, -1])
    if r.curriculum == "random" and r.T >= 100:
        E.add("Section sec:check", "loss on arrival / value, mean over tasks 31–100 (the write-up's number)",
              WRITEUP_31_100, np.nanmean(d["arrival"][:, 30:100], 1))
    paths = E.save(stem + "_errors", log)
    paths.append(C.write_text(stem + "_measured.txt", measured(d), log))
    return paths


def _ms(x) -> str:
    x = np.asarray(x, float).ravel()
    x = x[np.isfinite(x)]
    if not len(x):
        return "—"
    se = np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return f"{np.mean(x):.4g} (s.e. {se:.2g})"


def measured(d: dict) -> list:
    """What is measured with no equation, as text lines."""
    r = d["run"]
    B, m = d["P"].shape[0], r.m
    out = [f"  -- measured, no equation: {C.cell_text(r)}, {B} seeds, {r.T} tasks",
           f"  {CU.describe(r.curriculum, r.m, r.s, 0)}"]
    if d["diverged"].any():
        out.append(f"  DIVERGED (non-finite weights): {int(d['diverged'].sum())} of {B} seeds; their pools count as not "
                   "settled.  Clock (ii) fixes hη from ā² at the start of a task; if ā² grows much within a task the step "
                   "hη ā² does too (e.g. σ₀ = 0.1 at δ₀ = 0)")
    out += [
           f"  rank of the membership vectors trained by the last task: {_ms(d['ledger']['rank'][:, -1])}; "
           f"distinct combinations trained: {_ms(d['ledger']['distinct'][:, -1])}; the minimum for settling is m = {m}",
           f"  bound of eq. poolrate{'' if r.curriculum == 'random' else ' (uniform s-subsets; not a bound here)'}: "
           f"factor {PS.rate_bound(r.m, r.s):.5f} per task, {PS.efold_bound(r.m, r.s):.1f} tasks per "
           f"e-fold, {PS.tasks_to(r.m, r.s, 1e-2):.1f} tasks to 1e-2, {PS.tasks_to(r.m, r.s, 1e-3):.1f} to 1e-3"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ef = {k: -1 / np.log(d[k]) for k in ("factor", "factor_I", "factor_A")}
    out.append(f"  tasks per e-fold of Σ_e b_e𝒫_e: measured {_ms(ef['factor'])}; predicted A = I {_ms(ef['factor_I'])}, "
               f"measured A {_ms(ef['factor_A'])}")
    out.append("  settling time T_e(ε) (mean over settled pools and seeds) in trained tasks | tasks containing e | "
               "distinct combinations | distinct combinations containing e; pools not settled by the last task:")
    for e, st in d["settle"].items():
        uns = int(np.sum(~np.isfinite(st["tasks"])))
        out.append(f"    ε = {e:g}: {_ms(st['tasks'])} | {_ms(st['with_e'])} | {_ms(st['combos'])} | {_ms(st['combos_e'])}; "
                   f"{uns} of {B * m}; T(ε) = max_e T_e(ε): {_ms(st['T'])} over {int(np.sum(np.isfinite(st['T'])))} settled seeds")
    out.append("  𝒫_e at the last task: largest over pools, mean over seeds " + _ms(d["P"][:, -1].max(1))
               + "; prediction A = I " + _ms(d["pred"]["I"][:, -1].max(1)) + ", measured A " + _ms(d["pred"]["A"][:, -1].max(1)))
    parts = []
    for lo, hi in BINS:
        if lo < r.T:
            hi_ = r.T if hi is None else min(hi, r.T)
            parts.append(f"{lo + 1}–{hi_}: {np.nanmean(d['arrival'][:, lo:hi_]):.3e}")
    out.append("  loss on arrival / value, mean over seeds and tasks " + ", ".join(parts))
    out.append(f"  realized fraction: mean {np.nanmean(d['realized']):.4f}, smallest {np.nanmin(d['realized']):.4f} "
               f"(α = {d['alpha']:.4f})")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_args(ap, "stream")
    ap.add_argument("--no-figures", action="store_true", help="write the cells and checks only")
    args = ap.parse_args(argv)
    grid = C.load_grid(args)
    t0 = C.banner("run_stream", args, grid)
    runs = C.build_runs(args, grid)
    results = C.run(args, runs)
    paths, names = [], []
    for name, res in results.items():
        paths.append(C.save_cell(os.path.join(args.out, "cells", f"{name}.npz"), res))
        d = AN.derive(res)
        paths += checks(d, res, os.path.join(args.out, f"checks_{name}"))
        names.append(name)
    if not args.no_figures:
        import make_figures
        paths += make_figures.main(["--dir", args.out, "--cells", *names, "--config", args.config])
    C.done(t0, paths)


if __name__ == "__main__":
    main()
