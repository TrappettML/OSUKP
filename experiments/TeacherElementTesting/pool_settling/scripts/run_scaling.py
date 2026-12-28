"""Part C (README, "Parts"): how fast the pools settle under the random stream, against eq. poolrate, one sweep at a
time around the defaults: (m, s) ∈ {(8, 3), (10, 5), (16, 3), (16, 8), (32, 4)} at n₀ = 25 (N = m n₀), and at
(8, 3): n₀ ∈ {1, 5, 25, 100}, δ₀ ∈ {0, 1, 10, 100}, λ ∈ {1, 2, 4, 8}, σ₀ ∈ {0.3, 1} (the config's ``scaling``).

Reported per cell: the fitted decay factor per task of the b-weighted mean pool error Σ_e b_e𝒫_e/Σ_e b_e (2𝒫 of eq.
poolerr over Σ_e b_e; ``analysis.fit_factor``, the tasks where it is between 10⁻¹ and 10⁻⁸ of its start) against the
bound 1 − (m − s)/(m(m − 1)) of eq. poolrate and against the same fit of the two ledger-only predictions (README (c),
(d)); and T(10⁻²) = max_e T_e(10⁻²) against m(m − 1)/(m − s), the bound's tasks per e-fold.

Output in ``<out>`` (default ``results/scaling/``): ``cells/<cell>.npz`` (the raw records, which ``make_figures.py
--dir <out>`` draws like any other cell), ``scaling.csv`` (one row per cell and seed), ``scaling_errors.txt`` and its
figures (the fitted factor against the bound and the predictions), ``scaling_measured.txt``, and the figures
``figures/efold_ms.png``, ``figures/settle_ms.png`` and ``figures/factor_<sweep>.png`` for the other sweeps.

    python scripts/run_scaling.py --gpus                      # every sweep, 20 seeds, on the GPUs
    python scripts/run_scaling.py --sweep ms --seeds 4 --backend jax
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np

import _path  # noqa: F401
import common as C

import analysis as AN
import pool_settling as PS
from sscl_core import plotting as P

SWEEPS = ("ms", "n0", "delta0", "lam", "sigma0")
XLABEL = {"n0": "units per pool, n₀", "delta0": "imbalance δ₀", "lam": "learning per task λ", "sigma0": "initial scale σ₀"}


def first(x):
    return x[0] if isinstance(x, (list, tuple)) else x


def sweep_grids(grid: dict, sweeps) -> dict:
    """{sweep: [(x, grid overrides)]}: one sweep at a time, every other parameter at its default (the first value of
    the config's list)."""
    sc = grid.get("scaling") or {}
    base = {"curriculum": ["random"], "ms": [(int(grid["m"]), int(grid["s"]))], "n0": [first(grid.get("n0", 25))],
            "delta0": [first(grid.get("delta0", 0.0))], "lam": [first(grid.get("lam", 4.0))],
            "sigma0": [first(grid.get("sigma0", 1.0))]}
    out = {}
    for sw in sweeps:
        vals = sc.get(sw, [])
        if sw == "ms":
            out[sw] = [((int(m), int(s)), dict(base, ms=[(int(m), int(s))])) for m, s in vals]
        else:
            out[sw] = [(v, dict(base, **{sw: [v]})) for v in vals]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_args(ap, "scaling")
    ap.add_argument("--sweep", nargs="+", choices=SWEEPS, default=list(SWEEPS))
    args = ap.parse_args(argv)
    grid = C.load_grid(args)
    t0 = C.banner("run_scaling", args, grid)
    plan = sweep_grids(grid, args.sweep)
    runs, seen, members = [], set(), {}
    for sw, pts in plan.items():
        for x, over in pts:
            rs = C.build_runs(args, grid, **over)
            members.setdefault(sw, []).append((x, rs[0].name()))
            for r in rs:
                if (r.cell(), r.seed) not in seen:
                    seen.add((r.cell(), r.seed))
                    runs.append(r)
    results = C.run(args, runs)
    fd = C.fig_dir(args.out)
    paths, D = [], {}
    for name, res in results.items():
        paths.append(C.save_cell(os.path.join(args.out, "cells", f"{name}.npz"), res))
        D[name] = AN.derive(res)
    paths += [table(D, args.out), *errors(D, args.out)]
    paths.append(C.write_text(os.path.join(args.out, "scaling_measured.txt"), measured(D, members)))
    for sw, pts in members.items():
        if sw == "ms":
            paths += figures_ms(D, pts, fd)
        else:
            paths.append(figure_sweep(D, sw, pts, fd))
    C.done(t0, paths)


def _efold(f):
    with np.errstate(divide="ignore", invalid="ignore"):
        return -1.0 / np.log(np.asarray(f, float))


def table(D: dict, out: str) -> str:
    path = os.path.join(out, "scaling.csv")
    os.makedirs(out, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell", "m", "s", "n0", "N", "D", "delta0", "lam", "sigma0", "seed", "factor", "factor_pred_I",
                    "factor_pred_A", "bound_factor", "tasks_per_efold", "bound_tasks_per_efold", "T_1e-2", "T_1e-3",
                    "bound_tasks_to_1e-2", "bound_tasks_to_1e-3", "T_1e-2_distinct_combinations"])
        for name, d in D.items():
            r = d["run"]
            for i in range(len(d["factor"])):
                T2, T3 = d["settle"][1e-2]["T"][i], d["settle"][1e-3]["T"][i]
                c2 = d["settle"][1e-2]["combos"][i]
                w.writerow([name, r.m, r.s, r.n0, r.N, r.D, r.delta0, r.lam, r.sigma0, i, f"{d['factor'][i]:.6g}",
                            f"{d['factor_I'][i]:.6g}", f"{d['factor_A'][i]:.6g}", f"{PS.rate_bound(r.m, r.s):.6g}",
                            f"{_efold(d['factor'][i]):.5g}", f"{PS.efold_bound(r.m, r.s):.5g}",
                            "" if not np.isfinite(T2) else int(T2), "" if not np.isfinite(T3) else int(T3),
                            f"{PS.tasks_to(r.m, r.s, 1e-2):.1f}", f"{PS.tasks_to(r.m, r.s, 1e-3):.1f}",
                            "" if not np.isfinite(c2).all() else int(np.nanmax(c2))])
    return path


def errors(D: dict, out: str) -> list:
    E = C.Errors("Part C: decay factor per task of Σ_e b_e𝒫_e, random stream")
    for name, d in D.items():
        r = d["run"]
        if not np.isfinite(d["factor"]).any():
            continue
        tag = f"m={r.m} s={r.s} n0={r.n0} δ0={r.delta0:g} λ={r.lam:g} σ0={r.sigma0:g}"
        E.add("eq. poolrate", f"{tag}: factor (a bound: error ≤ 0)", PS.rate_bound(r.m, r.s), d["factor"])
        E.add("README (c), A = I", f"{tag}: factor", d["factor_I"], d["factor"])
        E.add("README (d), measured A", f"{tag}: factor", d["factor_A"], d["factor"])
    return E.save(os.path.join(out, "scaling_errors"))


def _ms(x) -> str:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return "—"
    se = np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return f"{np.mean(x):.4g} (s.e. {se:.2g})"


def measured(D: dict, members: dict) -> list:
    out = ["  -- Part C, measured: tasks per e-fold of Σ_e b_e𝒫_e (−1/ln factor) | bound m(m − 1)/(m − s) | "
           "T(1e-2) in tasks | bound's tasks to 1e-2 | T(1e-2) in distinct combinations | seeds settled to 1e-2"]
    for sw, pts in members.items():
        out.append(f"  sweep {sw}:")
        for x, name in pts:
            d = D[name]
            r = d["run"]
            st = d["settle"][1e-2]
            out.append(f"    {name}: {_ms(_efold(d['factor']))} | {PS.efold_bound(r.m, r.s):.4g} | {_ms(st['T'])} | "
                       f"{PS.tasks_to(r.m, r.s, 1e-2):.1f} | {_ms(np.nanmax(st['combos'], 1))} | "
                       f"{int(np.isfinite(st['T']).sum())} of {len(st['T'])}"
                       + (f"; DIVERGED in {int(d['diverged'].sum())} seeds (clock (ii): hη from ā² at the start of a task)"
                          if d["diverged"].any() else ""))
    return out


def figures_ms(D: dict, pts: list, fd: str) -> list:
    """(m, s) sweep: tasks per e-fold and T(10⁻²), each against the bound's tasks per e-fold m(m − 1)/(m − s)."""
    xs = np.array([PS.efold_bound(*x) for x, _ in pts])
    labels = [f"({x[0]}, {x[1]})" for x, _ in pts]
    paths = []
    for kind in ("efold", "settle"):
        fig, ax = C.new_fig()
        data = {"x": xs}
        for key, col, mk, lab in (("factor", C.COLOR, "o", "measured"), ("factor_I", "k", "x", "prediction, A = I"),
                                  ("factor_A", "0.45", "+", "prediction, measured A")):
            if kind == "settle" and key != "factor":
                continue
            ys = [(_efold(D[n][key]) if kind == "efold" else D[n]["settle"][1e-2]["T"]) for _, n in pts]
            mu = np.array([np.nanmean(y) if np.isfinite(y).any() else np.nan for y in ys])
            se = np.array([np.nanstd(y, ddof=1) / np.sqrt(np.isfinite(y).sum()) if np.isfinite(y).sum() > 1 else 0 for y in ys])
            if key == "factor":
                ax.errorbar(xs, mu, yerr=se, fmt=mk, color=col, ms=5, capsize=2, zorder=4)
            else:
                ax.plot(xs, mu, mk, color=col, ms=7, zorder=5)
            data[key] = mu
        for x, y, t in zip(xs, data["factor"], labels):
            if np.isfinite(y):
                ax.annotate(t, (x, y), textcoords="offset points", xytext=(5, -10), fontsize=P.FS_MIN, color=P.GREY_CAPTION)
        lo, hi = 0, xs.max() * 1.1
        if kind == "efold":
            ax.plot([lo, hi], [lo, hi], color="k", ls="-.", lw=1.2)
            hs = [C.line_handle("measured, mean ± s.e.", C.COLOR, marker="o"), C.line_handle("prediction, A = I", "k", marker="x"),
                  C.line_handle("prediction, measured A", "0.45", marker="+"), C.line_handle("bound, eq. poolrate", "k", "-.")]
            ax.set_ylabel("tasks per e-fold of Σ_e b_e𝒫_e")
        else:
            tt = np.array([PS.tasks_to(*x, 1e-2) for x, _ in pts])
            o = np.argsort(xs)
            ax.plot(xs[o], tt[o], color="k", ls="-.", lw=1.2)
            hs = [C.line_handle("T(10⁻²) = max_e T_e, mean ± s.e.", C.COLOR, marker="o"),
                  C.line_handle("bound: tasks to 10⁻² of the start", "k", "-.")]
            ax.set_ylabel("tasks until every 𝒫_e < 10⁻²")
            data["bound_tasks"] = tt
        ax.yaxis.label.set_text(C.glyphs(ax.yaxis.label.get_text()))
        ax.set_xlabel("m(m − 1)/(m − s): tasks per e-fold of the bound")
        r0 = D[pts[0][1]]["run"]
        paths.append(C.finish(fig, f"{fd}/{kind}_ms", f"random stream, n₀ = {r0.n0}, δ₀ = {r0.delta0:g}, λ = {r0.lam:g}",
                              "One point per (m, s), N = m n₀; mean over seeds ± 1 s.e. The fit takes the tasks where "
                              "Σ_e b_e𝒫_e is between 10⁻¹ and 10⁻⁸ of its start.", hs, data))
    return paths


def figure_sweep(D: dict, sw: str, pts: list, fd: str) -> str:
    """A sweep at (8, 3): the fitted factor per task against the swept parameter, with the bound and the predictions."""
    fig, ax = C.new_fig()
    x = np.arange(len(pts))
    data = {}
    for key, col, mk, lab in (("factor", C.COLOR, "o", "measured"), ("factor_I", "k", "x", "prediction, A = I"),
                              ("factor_A", "0.45", "+", "prediction, measured A")):
        ys = [D[n][key] for _, n in pts]
        mu = np.array([np.nanmean(y) if np.isfinite(y).any() else np.nan for y in ys])
        se = np.array([np.nanstd(y, ddof=1) / np.sqrt(np.isfinite(y).sum()) if np.isfinite(y).sum() > 1 else 0 for y in ys])
        if key == "factor":
            ax.errorbar(x, mu, yerr=se, fmt=mk, color=col, ms=5, capsize=2, zorder=4)
        else:
            ax.plot(x, mu, mk, color=col, ms=7, zorder=5)
        data[key] = mu
    r0 = D[pts[0][1]]["run"]
    ax.axhline(PS.rate_bound(r0.m, r0.s), color="k", ls="-.", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v, _ in pts])
    ax.set_xlim(-0.5, len(pts) - 0.5)
    ax.set_xlabel(C.glyphs(XLABEL[sw]))
    ax.set_ylabel("decay factor per task")
    return C.finish(fig, f"{fd}/factor_{sw}", f"random stream, m = {r0.m}, s = {r0.s}",
                    "Fitted decay factor per task of Σ_e b_e𝒫_e (the tasks where it is between 10⁻¹ and 10⁻⁸ of its "
                    "start); mean over seeds ± 1 s.e. Smaller is faster. Other parameters at their defaults.",
                    [C.line_handle("measured, mean ± s.e.", C.COLOR, marker="o"), C.line_handle("prediction, A = I", "k", marker="x"),
                     C.line_handle("prediction, measured A", "0.45", marker="+"), C.line_handle("bound, eq. poolrate", "k", "-.")],
                    data)


if __name__ == "__main__":
    main()
