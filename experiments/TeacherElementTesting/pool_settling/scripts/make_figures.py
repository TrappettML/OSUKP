"""The figures of Part A (README, "Parts"), one standalone file with one axis each, for every cell of a results
directory, and ``tables/settling_<cell>.csv`` (one row per pool, seed and ε).

Per cell (``<cell>`` = ``random_m8_s3_n25_d0_lam4`` …), in ``<dir>/figures/``:

* ``pool_error_<cell>.png``: 𝒫_e against task number, one colour per pool (mean ± s.e. over seeds); the two
  predictions of README (c) in the same colour (A = I dotted, measured A dashed); the b-weighted mean
  Σ_e b_e𝒫_e/Σ_e b_e (black) and the bound of eq. poolrate on it (black, dash-dot);
* ``settling_{tasks,with_e,combos}_<cell>.png``: histograms of T_e(ε) over pools and seeds, ε = 10⁻¹, 10⁻², 10⁻³, in
  trained tasks, in tasks containing e and in distinct combinations trained so far;
* ``Y_<cell>_task<k>.png``: the matrix Y of one seed after task k, k in the config's ``snapshots``;
* ``scatter_{I,A}_<cell>.png``: measured 𝒫_e against 𝒫_e^pred (A = I, measured A), every pool, task and seed;
* ``arrival_<cell>.png``: the loss on arrival over the value of the task (the write-up's check);
* ``units_<cell>.png``: the spread of cos(Ω_i, U_e) over the units i of p_e;

and, for every grid point with more than one curriculum, ``curricula_<point>.png`` (the largest 𝒫_e against task
number per curriculum, with its prediction) and ``tables/curricula_<point>.csv``.

    python scripts/make_figures.py                          # every cell in results/stream
    python scripts/make_figures.py --dir results/stream --cells random_m8_s3_n25_d0_lam4
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np

import _path  # noqa: F401
import common as C

import analysis as AN
import curricula as CU
import pool_settling as PS
from sscl_core import plotting as P
from sscl_core.config import load_config

CUR_COLOR = {"one": "#D55E00", "blocks": "#E69F00", "tied": "#CC79A7", "minimal": "#009E73", "chain": "#56B4E9",
             "random": "#0072B2"}
EPS_COLOR = {1e-1: P.N_SHADES[1], 1e-2: P.N_SHADES[3], 1e-3: P.N_SHADES[5]}
UNIT_LABEL = {"tasks": "trained tasks", "with_e": "trained tasks that contain e",
              "combos": "distinct combinations trained so far"}
YFLOOR = 1e-22


def _ylim_log(ax, *arrays):
    v = np.concatenate([np.asarray(a, float).ravel() for a in arrays])
    v = v[np.isfinite(v) & (v > 0)]
    if len(v):
        ax.set_ylim(max(v.min(), YFLOOR) / 3, v.max() * 3)


def pool_error(d: dict, name: str, fd: str) -> str:
    r, Pm = d["run"], d["P"]
    B, T1, m = Pm.shape
    k = np.arange(T1)
    cols = C.pool_colors(m)
    fig, ax = C.new_fig()
    data = {"task": k}
    for e in range(m):
        mu, se = AN.mean_se(Pm[:, :, e])
        C.band(ax, k, mu, se, color=cols[e], lw=1.3)
        pI, pA = d["pred"]["I"][:, :, e].mean(0), d["pred"]["A"][:, :, e].mean(0)
        ax.plot(k, pI, color=cols[e], ls=":", lw=1.0)
        ax.plot(k, pA, color=cols[e], ls="--", lw=0.9)
        data.update({f"P{e}": Pm[:, :, e], f"predI{e}": pI, f"predA{e}": pA})
    mw = d["Pw"].mean(0)
    ax.plot(k, mw, color="k", lw=P.LW_MEAN, zorder=5)
    ax.plot(k, mw[0] * d["bound"], color="k", ls="-.", lw=1.2, zorder=5)
    data.update(Pw=d["Pw"], bound=mw[0] * d["bound"])
    ax.set_yscale("log")
    _ylim_log(ax, [np.nanmean(Pm, 0)], [mw])
    ax.set_xlabel("trained tasks")
    ax.set_ylabel(r"pool error $\mathcal{P}_e$")
    rnd = r.curriculum == "random"
    bnd = "the bound of eq. poolrate on it" if rnd else "eq. poolrate's bound for uniform s-subsets (a reference here)"
    return C.finish(fig, f"{fd}/pool_error_{name}", C.cell_text(r),
                    f"One colour per pool (e = 0 … {m - 1}); mean of {B} seeds, band ±1 s.e. Same colour: the ledger-only "
                    "prediction [Π_K C₀ Π_Kᵀ]_ee/b_e with A = I (dotted) and with the measured A_e (dashed). Black: "
                    f"Σ_e b_e𝒫_e/Σ_e b_e; dash-dot: {bnd}.",
                    [C.line_handle("measured", "0.4"), C.line_handle("prediction, A = I", "0.4", ":"),
                     C.line_handle("prediction, measured A", "0.4", "--"),
                     C.line_handle("b-weighted mean", "k", lw=P.LW_MEAN),
                     C.line_handle("bound, eq. poolrate" if rnd else "random-stream bound, eq. poolrate", "k", "-.")],
                    data)


def settling_hist(d: dict, name: str, fd: str, unit: str) -> str:
    r = d["run"]
    B, m = d["P"].shape[0], r.m
    fig, ax = C.new_fig()
    data, hs, notes = {}, [], []
    allv = np.concatenate([d["settle"][e][unit].ravel() for e in d["settle"]])
    allv = allv[np.isfinite(allv)]
    hi = float(allv.max()) if len(allv) else 1.0
    bins = np.arange(-0.5, hi + 1.5) if hi <= 80 else np.linspace(0, hi * 1.02, 41)
    for e, st in d["settle"].items():
        x = st[unit].ravel()
        ok = np.isfinite(x)
        if ok.any():
            ax.hist(x[ok], bins=bins, histtype="step", color=EPS_COLOR.get(e, "k"), lw=1.6)
        hs.append(C.line_handle(f"ε = {e:g}", EPS_COLOR.get(e, "k")))
        notes.append(f"ε = {e:g}: {int((~ok).sum())}")
        data[f"eps{e:g}"] = x
        if unit == "tasks":
            ax.axvline(PS.tasks_to(r.m, r.s, e), color=EPS_COLOR.get(e, "k"), ls=":", lw=P.LW_REF)
    if unit in ("combos",):
        ax.axvline(m, color="k", ls="--", lw=P.LW_REF)
        hs.append(C.line_handle("m: the fewest that identify the pools", "k", "--", lw=P.LW_REF))
    if unit == "tasks":
        hs.append(C.line_handle("bound of eq. poolrate, tasks to ε" if r.curriculum == "random" else
                                "random-stream bound (eq. poolrate), tasks to ε", "0.4", ":", lw=P.LW_REF))
    ax.set_xlabel(rf"$T_e(\varepsilon)$, in {UNIT_LABEL[unit]}")
    ax.set_ylabel(f"pools × seeds (of {B * m})")
    return C.finish(fig, f"{fd}/settling_{unit}_{name}", C.cell_text(r),
                    "T_e(ε): the first task after which 𝒫_e stays below ε to the end of the run. Pools not settled by "
                    "the last task (not drawn): " + ", ".join(notes) + ".", hs, data)


def y_map(d: dict, name: str, fd: str, k: int, seed: int) -> str:
    r = d["run"]
    Y = d["Y"][seed, k]
    m = r.m
    fig, axes = P.grid(1, 1, panel=(3.4, 3.0), extra_w=0.7)
    ax = axes[0, 0]
    im = P.heat_map(ax, np.clip(Y, -1, 1), Y if m <= 10 else None, list(range(m)), list(range(m)), cmap="RdBu_r",
                    vmin=-1, vmax=1, text_fmt=lambda v: f"{v:.2f}")
    if m > 12:
        tk = list(range(0, m, 4))
        ax.set_xticks(tk); ax.set_xticklabels([str(t) for t in tk])
        ax.set_yticks(tk); ax.set_yticklabels([str(t) for t in tk])
    fig.colorbar(im, ax=ax, shrink=0.9)
    ax.set_xlabel("element e")
    ax.set_ylabel("pool e′")
    return C.finish(fig, f"{fd}/Y_{name}_task{k}", f"{C.cell_text(r)}, seed {seed}, after task {k}",
                    "Y_e′e = û_e′·U_e/(D√b_e): what pool e′ (row) holds of element e (column); settled pools give the "
                    "identity. Colour clipped to [−1, 1].", data={"Y": Y})


def scatter(d: dict, name: str, fd: str, key: str) -> str:
    r, Pm = d["run"], d["P"]
    pred = d["pred"][key]
    B, T1, m = Pm.shape
    task = np.broadcast_to(np.arange(T1)[None, :, None], Pm.shape)[:, 1:].ravel()
    x, y = pred[:, 1:].ravel(), Pm[:, 1:].ravel()
    ok = (x > YFLOOR) & (y > YFLOOR)
    fig, axes = P.grid(1, 1, panel=(3.6, 3.4), extra_w=0.7)
    ax = axes[0, 0]
    sc = ax.scatter(x[ok], y[ok], c=task[ok], s=3, cmap="viridis", alpha=0.5, lw=0, rasterized=True, zorder=3)
    fig.colorbar(sc, ax=ax, shrink=0.9, label="task")
    lo, hi = min(x[ok].min(), y[ok].min()), max(x[ok].max(), y[ok].max())
    ax.plot([lo, hi], [lo, hi], color="k", ls="--", lw=P.LW_REF, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    lab = "A = I" if key == "I" else "measured A"
    ax.set_xlabel(rf"$\mathcal{{P}}_e^{{\rm pred}}$ ({lab})")
    ax.set_ylabel(r"measured $\mathcal{P}_e$")
    return C.finish(fig, f"{fd}/scatter_{key}_{name}", C.cell_text(r),
                    f"Every pool, task and seed ({B} seeds); colour: task number. Dashed: measured = predicted. "
                    f"Values below {YFLOOR:g} left out.", data={"pred": x, "meas": y, "task": task})


def arrival(d: dict, name: str, fd: str) -> str:
    r = d["run"]
    T = d["arrival"].shape[1]
    k = np.arange(1, T + 1)
    fig, ax = C.new_fig()
    for key, ls, lab in (("arrival", "-", "on arrival"), ("after", "--", "after training")):
        mu, se = AN.mean_se(d[key])
        C.band(ax, k, mu, se, color=C.COLOR, ls=ls, lw=P.LW_TRACE)
    hs = [C.line_handle("loss on arrival / value", C.COLOR), C.line_handle("loss after the task / value", C.COLOR, "--")]
    if r.curriculum == "random" and T >= 100:
        ax.plot([31, 100], [5e-3, 5e-3], color="k", lw=2.4, zorder=6)
        hs.append(C.line_handle("write-up, tasks 31–100", "k", lw=2.4))
    ax.set_yscale("log")
    _ylim_log(ax, [np.nanmean(d["arrival"], 0)], [np.nanmean(d["after"], 0)])
    ax.set_xlabel("task")
    ax.set_ylabel("loss / value of the task")
    return C.finish(fig, f"{fd}/arrival_{name}", C.cell_text(r),
                    "Mean over seeds ±1 s.e. The value is v_t = B_t/2, the loss at zero output (eq. value).", hs,
                    {"arrival": d["arrival"], "after": d["after"]})


def units(res: dict, d: dict, name: str, fd: str) -> str:
    r = d["run"]
    cos = res["state"]["cos"]                                   # (B, T + 1, m, n0)
    T1 = cos.shape[1]
    flat = np.moveaxis(cos, 1, 0).reshape(T1, -1)
    q = np.nanpercentile(flat, [10, 50, 90], axis=1)
    k = np.arange(T1)
    fig, ax = C.new_fig()
    ax.fill_between(k, q[0], q[2], color=C.COLOR, alpha=P.ALPHA_BAND, lw=0)
    ax.plot(k, q[1], color=C.COLOR, lw=P.LW_TRACE)
    ax.axhline(1.0, color=P.GREY_REF, ls="--", lw=P.LW_REF)
    ax.set_xlabel("trained tasks")
    ax.set_ylabel(r"cos$(\Omega_i, U_e)$, $i \in p_e$")
    return C.finish(fig, f"{fd}/units_{name}", C.cell_text(r),
                    "Over every unit i of every pool p_e and seed: median (line) and 10–90 % (band) of the cosine between its "
                    "effective weight and its element. No target (README): it says whether the whole pool or a few units "
                    "carry the element; components of single units off the element can cancel in the pool map.",
                    [C.line_handle("median", C.COLOR)], {"q10": q[0], "q50": q[1], "q90": q[2]})


def table(d: dict, name: str, td: str) -> str:
    """``tables/settling_<cell>.csv``: one row per pool, seed and ε."""
    r = d["run"]
    os.makedirs(td, exist_ok=True)
    path = os.path.join(td, f"settling_{name}.csv")
    B, T1, m = d["P"].shape
    b = d["b"] if "b" in d else None
    led = d["ledger"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["curriculum", "m", "s", "n0", "delta0", "lam", "sigma0", "seed", "pool", "b_e", "eps",
                    "T_tasks", "T_tasks_with_e", "T_combinations", "T_combinations_with_e",
                    "P_start", "P_end", "P_pred_I_end", "P_pred_A_end", "count_e_end", "distinct_with_e_end", "rank_end"])
        for i in range(B):
            for e in range(m):
                for eps, st in d["settle"].items():
                    w.writerow([r.curriculum, r.m, r.s, r.n0, r.delta0, r.lam, r.sigma0, d["seeds"][i], e,
                                f"{d['b'][i, e]:.6g}", f"{eps:g}"]
                               + [("" if not np.isfinite(st[u][i, e]) else int(st[u][i, e]))
                                  for u in ("tasks", "with_e", "combos", "combos_e")]
                               + [f"{d['P'][i, 0, e]:.6g}", f"{d['P'][i, -1, e]:.6g}", f"{d['pred']['I'][i, -1, e]:.6g}",
                                  f"{d['pred']['A'][i, -1, e]:.6g}", int(led["counts"][i, -1, e]),
                                  int(led["distinct_e"][i, -1, e]), int(led["rank"][i, -1])])
    return path


def compare(derived: dict, fd: str, td: str) -> list:
    """One figure and one table per grid point with more than one curriculum."""
    groups = {}
    for name, d in derived.items():
        r = d["run"]
        key = name[len(r.curriculum) + 1:]
        groups.setdefault(key, []).append(d)
    paths = []
    for key, ds in groups.items():
        if len(ds) < 2:
            continue
        ds = sorted(ds, key=lambda d: CU.CODE[d["run"].curriculum])
        fig, ax = C.new_fig()
        hs, data, rows = [], {}, []
        for d in ds:
            r = d["run"]
            col = CUR_COLOR[r.curriculum]
            k = np.arange(d["P"].shape[1])
            top = d["P"].max(2)
            ax.plot(k, top.mean(0), color=col, lw=P.LW_TRACE)
            ax.plot(k, d["pred"]["I"].max(2).mean(0), color=col, ls=":", lw=1.0)
            hs.append(C.line_handle(f"{CU.CODE[r.curriculum]} {CU.LABEL[r.curriculum]} (rank {d['rank_items']})", col))
            data[r.curriculum] = top
            st = d["settle"][1e-2]
            rows.append([CU.CODE[r.curriculum], r.curriculum, d["rank_items"], r.m, r.T, len(top),
                         f"{np.mean(d['P'][:, -1] < 1e-2):.3f}", f"{top[:, -1].mean():.4g}", f"{d['pred']['I'].max(2)[:, -1].mean():.4g}",
                         f"{d['pred']['A'].max(2)[:, -1].mean():.4g}", int(np.isfinite(st['T']).sum()),
                         _mean(st["T"]), _mean(st["combos"].max(1)), _mean(-1 / np.log(d["factor"])), f"{PS.efold_bound(r.m, r.s):.4g}"])
        hs.append(C.line_handle("prediction, A = I", "0.4", ":"))
        ax.set_yscale("log")
        _ylim_log(ax, *[d["P"].max(2).mean(0) for d in ds])
        ax.axhline(1e-2, color=P.GREY_REF, ls="--", lw=P.LW_REF)
        ax.set_xlabel("trained tasks")
        ax.set_ylabel(r"largest pool error, $\max_e \mathcal{P}_e$")
        paths.append(C.finish(fig, f"{fd}/curricula_{key}", C.cell_text(ds[0]["run"], curriculum=False),
                              "Mean over seeds of the largest pool error; dotted: its ledger-only prediction (A = I). "
                              "Dashed grey: 10⁻². Same number of tasks in every curriculum.", hs, data))
        os.makedirs(td, exist_ok=True)
        path = os.path.join(td, f"curricula_{key}.csv")
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["code", "curriculum", "rank", "m", "tasks", "seeds", "share_of_pools_below_1e-2_at_end",
                        "max_P_end", "max_P_pred_I_end", "max_P_pred_A_end", "seeds_settled_1e-2", "T_1e-2_tasks",
                        "T_1e-2_distinct_combinations", "tasks_per_efold", "bound_tasks_per_efold"])
            w.writerows(rows)
        paths.append(path)
    return paths


def _mean(x) -> str:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return f"{x.mean():.4g}" if len(x) else ""


def main(argv=None) -> list:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=os.path.join(_path.ROOT, "results", "stream"), help="run_stream.py's --out")
    ap.add_argument("--cells", nargs="*", default=None, help="cell names (default: every cells/*.npz)")
    ap.add_argument("--config", default=os.path.join(_path.ROOT, "configs", "defaults.py"))
    ap.add_argument("--seed", type=int, default=0, help="index of the seed whose Y is drawn")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    snaps = [int(k) for k in cfg.get("snapshots", PS.SNAPSHOTS)]
    fd, td = C.fig_dir(args.dir), os.path.join(args.dir, "tables")
    paths, derived = [], {}
    for f in C.cell_files(args.dir, args.cells):
        name = os.path.basename(f)[:-4]
        res = C.load_cell(f)
        d = AN.derive(res)
        d["b"], d["seeds"] = res["b"], [r["seed"] for r in res["runs"]]
        T = d["run"].T
        seed = min(args.seed, len(d["seeds"]) - 1)
        paths.append(pool_error(d, name, fd))
        paths += [settling_hist(d, name, fd, u) for u in UNIT_LABEL]
        paths += [y_map(d, name, fd, k, seed) for k in snaps if k <= T]
        paths += [scatter(d, name, fd, key) for key in ("I", "A")]
        paths.append(arrival(d, name, fd))
        paths.append(units(res, d, name, fd))
        paths.append(table(d, name, td))
        derived[name] = d
    paths += compare(derived, fd, td)
    return paths


if __name__ == "__main__":
    for p in main():
        print(f"  wrote {p}")
