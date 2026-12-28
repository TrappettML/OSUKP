"""run_two_task.py: transfer and retention of two tasks against the similarity of their teachers.

The experiment of ``gating_mft/scripts/run_overlap.py`` (December 13) redone with the teacher of the online
set-union knapsack write-up as of December 12 (eq. teacher: Θ = Σ_{e∈E} √b_e U_e over m random orthonormal
directions U_e; no phase, no frequency) and its student (both layers trained, eq. pop, clock (ii), gauge projection at δ₀; random gates, eq. gate).  See
``teacher_overlap.py`` for the setting.

* Task 1 is a uniform s-subset E₁ of the m elements.  Task 2 comes in s + 1 versions that share
  o = s, s − 1, …, 0 elements with E₁ (o = s is task 1 again); its teacher similarity is
  ρ = Σ_{e∈E₁∩E₂} b_e/√(B₁B₂) (o/s at σ_b = 0).
* Every seed trains task 1 from the same initial network, then every version of task 2 from the network task 1 left,
  once with the trained student and once in the key-held model (readout frozen at a⁽⁰⁾, Section sec:keyheld) on
  the same draws.  Task 1's gate is drawn once per seed; for the random gate, task 2's gate is the same for every
  version, so versions differ only in the teacher.
* Error of task j: |Θ̂_j − Θ_j|²/(D B_j) = 2L_j/B_j through task j's own gate and the current readout (1 is a
  network with zero output); signal x_j = Θ_j·Θ̂_j/(D B_j) (eq. x).  Transfer is task 2 at the switch, retention
  task 1 at the end.

Output in ``results/two_task/``, per cell (``N…_m…_s…_f…_sb…_lam…_d…``):
``figures/<cell>/``, one PNG per (kind, gate), kind ∈ {task1_error, task2_error, vs_rho_error, vs_rho_signal},
with an ``INDEX.md``; ``figdata/<cell>/``, the arrays each figure plots, one ``.npz`` per figure with the same stem;
and ``tables/two_task_{cell}.csv``, one row per comparison: theory (key-held model on the same draws), simulation
± s.e. over seeds, and the error (simulated minus theory).  The closed form of the key-held model at D → ∞
(``keyheld_closed``) is checked against the key-held runs and its largest deviation printed.

    python scripts/run_two_task.py                          # N = 200, (m, s) = (8, 3), f = 0.1, 10 seeds
    python scripts/run_two_task.py --m 10 --s 5 --f 0.2     # the element counts of run_overlap.py
    python scripts/run_two_task.py --delta0 100             # large imbalance: the key-held model should be exact
    python scripts/run_two_task.py --sigma-b 0              # equal amplitudes: ρ = o/s exactly
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time

import numpy as np

import _path  # noqa: F401

import teacher_overlap as TO
from sscl_core import plotting as P


def run_seed(seed: int, args) -> dict:
    """One seed: every gate, every version of task 2, trained student and key-held model."""
    D = args.D or 4 * args.N
    su = TO.make_setup(seed, args.N, args.m, args.s, D, args.sigma_b, args.sigma0, args.delta0)
    shared = list(range(args.s, -1, -1))
    pairs = [TO.task_pair(su, o) for o in shared]
    tc1 = TO.teacher(su, pairs[0][0])
    nbar_g = max(1, int(round(args.f * args.N)))
    out = {}
    for kind in args.gate:
        nbar = args.N if kind == "none" else nbar_g
        g1 = TO.gate(su, kind, tc1["E"], nbar, args.beta, np.random.default_rng([seed, 2, 1, TO.GATES.index(kind)]))
        V = len(shared)
        rec = {k: np.zeros((V, 2 * args.n_s + 1, 2, 2)) for k in ("sim", "kh")}   # (version, step, task, (E, x))
        rho, O12, O21, B2, closed = np.zeros(V), np.zeros(V), np.zeros(V), np.zeros(V), []
        for i, (o, (E1, E2)) in enumerate(zip(shared, pairs)):
            tc2 = TO.teacher(su, E2)
            g2 = TO.gate(su, kind, E2, nbar, args.beta, np.random.default_rng([seed, 2, 2, TO.GATES.index(kind)]))
            tasks = [(g1, tc1), (g2, tc2)]
            for key, held in (("sim", False), ("kh", True)):
                th, a, r1 = TO.train_task(su["theta0"], su["a0"], g1, tc1, tasks, args.lam, args.n_s, D, args.delta0, held)
                _, _, r2 = TO.train_task(th, a, g2, tc2, tasks, args.lam, args.n_s, D, args.delta0, held)
                rec[key][i] = np.concatenate([r1, r2[1:]])
            k1, k2 = g1 * su["a0"], g2 * su["a0"]
            rho[i] = TO.similarity(su, E1, E2)
            O12[i], O21[i] = k1 @ k2 / (k2 @ k2), k1 @ k2 / (k1 @ k1)
            B2[i] = tc2["B"]
            abar2 = k1 @ k1 / nbar
            closed.append(TO.keyheld_closed(TO.alpha(args.lam, args.n_s), O12[i], O21[i], tc1["B"], tc2["B"],
                                            rho[i] * math.sqrt(tc1["B"] * tc2["B"]), args.sigma0 ** 2 * abar2 / nbar))
        out[kind] = dict(**rec, rho=rho, O12=O12, O21=O21, B1=tc1["B"], B2=B2, closed=closed,
                         gate_overlap=np.full(V, np.nan) if kind == "none" else O12)
    return out


# ---------------------------------------------------------------------------
# table
# ---------------------------------------------------------------------------
QUANT = (("transfer: task-2 error at the switch", "E", 1, "n_s"),
         ("retention: task-1 error at the end", "E", 0, "end"),
         ("transfer: task-2 signal x at the switch", "x", 1, "n_s"),
         ("retention: task-1 signal x at the end", "x", 0, "end"),
         ("forgetting: task-1 error, end minus switch", "dE", 0, None))


def pick(R, q, task, at, n_s):
    """(seeds, versions) of one quantity from rec arrays (seeds, versions, steps, task, (E, x))."""
    if q == "dE":
        return R[:, :, -1, task, 0] - R[:, :, n_s, task, 0]
    k = 0 if q == "E" else 1
    return R[:, :, n_s if at == "n_s" else -1, task, k]


def table(res, args, path):
    rows = []
    shared = list(range(args.s, -1, -1))
    n = len(res)
    for kind in args.gate:
        S = np.stack([r[kind]["sim"] for r in res])
        K = np.stack([r[kind]["kh"] for r in res])
        rho = np.stack([r[kind]["rho"] for r in res]).mean(0)
        for name, q, task, at in QUANT:
            sim, th = pick(S, q, task, at, args.n_s), pick(K, q, task, at, args.n_s)
            err = sim - th                                    # paired: same draws
            for i, o in enumerate(shared):
                se = err[:, i].std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
                rows.append(dict(gate=kind, shared=o, rho=rho[i], quantity=name, equation="rmap, theta (key-held)",
                                 theory=th[:, i].mean(), simulation=sim[:, i].mean(),
                                 sim_se=sim[:, i].std(ddof=1) / math.sqrt(n) if n > 1 else float("nan"),
                                 error=err[:, i].mean(), error_se=se,
                                 rel_error=err[:, i].mean() / th[:, i].mean() if abs(th[:, i].mean()) > 1e-12 else float("nan")))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
#: one figure per (kind, gate): file stem, y label, what the caption says the panel shows
KINDS = {
    "task1_error": ("task-1 error", "the error of task 1 over both tasks"),
    "task2_error": ("task-2 error", "the error of task 2 over both tasks"),
    "vs_rho_error": ("error", "Task 1 at the end (●) and task 2 at the switch (□), error"),
    "vs_rho_signal": ("signal $x$", r"Task 1 at the end (●) and task 2 at the switch (□), signal $x_j=\Theta_j\cdot\hat\Theta_j/(DB_j)$"),
}
PANEL1 = (3.6, 2.6)          # inches: one standalone panel


def gate_title(kind, args):
    if kind == "none":
        return TO.GATE_LABEL[kind]
    lab = TO.GATE_LABEL[kind] + f", n̄ = {max(1, int(round(args.f * args.N)))}"
    return lab + (rf", $\beta$ = {args.beta:g}" if kind == "element" else "")


def figures(res, args, cell):
    """One PNG per (kind, gate) in ``figures/<cell>/``, its plotted arrays in ``figdata/<cell>/`` (same stem), and
    ``figures/<cell>/INDEX.md``."""
    from matplotlib.lines import Line2D
    s, T = args.s, args.n_s
    shared = np.arange(s, -1, -1)
    x = np.arange(2 * T + 1)
    n = len(res)
    D = args.D or 4 * args.N
    al = TO.alpha(args.lam, args.n_s)
    fig_dir = os.path.join(args.out, "figures", cell)
    dat_dir = os.path.join(args.out, "figdata", cell)
    os.makedirs(dat_dir, exist_ok=True)
    col = {o: P.n_shade(o, s + 1) for o in shared}                 # darkest = most shared
    se = lambda v: v.std(0, ddof=1) / math.sqrt(n) if n > 1 else np.zeros(v.shape[1:])
    extra = (f"N = {args.N}, D = {D}, m = {args.m}, s = {s}, f = {args.f:g}\n"
             f"$\\sigma_b$ = {args.sigma_b:g}, $n_s$ = {args.n_s}, {n} seeds\nteacher: random directions")
    h_shared = [Line2D([], [], color=col[o], lw=P.LW_TRACE, label=f"{o} shared" + (" (same task)" if o == s else ""))
                for o in shared]
    h_model = [Line2D([], [], color="k", lw=P.LW_TRACE, label="trained student"),
               Line2D([], [], color="k", lw=0.9, ls="--", label="key-held model")]
    h_mark = [Line2D([], [], color="k", marker="o", lw=0, label="task 1 at the end"),
              Line2D([], [], color="k", marker="s", mfc="none", lw=0, label="task 2 at the switch"),
              Line2D([], [], color=P.GREY_REF, lw=1.0, ls="--", label="key-held model")]
    figs = []                                                        # (kind, gate, fig, ax, data)
    for kind in args.gate:
        S = np.stack([r[kind]["sim"] for r in res])                # (seeds, versions, steps, task, (E, x))
        K = np.stack([r[kind]["kh"] for r in res])
        rho = np.stack([r[kind]["rho"] for r in res])
        O12 = np.stack([r[kind]["O12"] for r in res])
        base = {"shared": shared, "rho": rho, "key_overlap_O12": O12}
        for task in (0, 1):
            fig, axes = P.grid(1, 1, panel=PANEL1)
            ax = axes[0, 0]
            P.ref_line(ax, 1.0)
            P.event_line(ax, T)
            sim, kh = S[:, :, :, task, 0], K[:, :, :, task, 0]
            for i, o in enumerate(shared):
                mu = sim[:, i].mean(0)
                P.band(ax, x, mu - se(sim[:, i]), mu + se(sim[:, i]), col[o])
                ax.plot(x, mu, color=col[o], lw=P.LW_TRACE, zorder=4 + i)
                ax.plot(x, kh[:, i].mean(0), color=col[o], lw=0.9, ls="--", zorder=10)
            ax.set_xlabel("step (task 1 | task 2)")
            name = f"task{task + 1}_error"
            ax.set_ylabel(KINDS[name][0])
            cap = (rf"Seed mean of the error $|\hat\Theta_j-\Theta_j|^2/(DB_j)$ of task {task + 1} through its own gate, "
                   rf"band ±1 s.e. over {n} seeds; dashed: the key-held model on the same draws (readout frozen, "
                   rf"$\alpha$ = {al:.4f}); dotted: the switch to task 2; grey: 1, zero output.")
            data = dict(base, step=x, sim_error=sim, keyheld_error=kh, sim_mean=sim.mean(0), keyheld_mean=kh.mean(0))
            figs.append((name, kind, fig, ax, data, cap, h_shared + h_model))
        for name, q, k in (("vs_rho_error", "E", 0), ("vs_rho_signal", "x", 1)):
            fig, axes = P.grid(1, 1, panel=PANEL1)
            ax = axes[0, 0]
            P.ref_line(ax, 1.0 if q == "E" else 0.0)
            rm = rho.mean(0)
            data = dict(base, rho_mean=rm)
            for (task, at, mk, fc, lab) in ((0, "end", "o", "k", "task1_end"), (1, "n_s", "s", "none", "task2_switch")):
                sim, th = pick(S, q, task, at, T), pick(K, q, task, at, T)
                ax.plot(rm, th.mean(0), color=P.GREY_REF, ls="--", lw=1.0, zorder=2)
                ax.errorbar(rm, sim.mean(0), yerr=se(sim), color="k", marker=mk, mfc=fc, ms=5, lw=0, elinewidth=1.0,
                            capsize=2, zorder=4)
                data[f"sim_{lab}"], data[f"keyheld_{lab}"] = sim, th
            ax.set_xlim(-0.05, 1.05)
            ax.set_xlabel(r"teacher similarity $\rho$")
            ax.set_ylabel(KINDS[name][0])
            cap = (rf"{KINDS[name][1]} against the teacher similarity $\rho$ (seed mean); bars ±1 s.e. over {n} seeds; "
                   rf"dashed grey: the key-held model on the same draws (readout frozen, $\alpha$ = {al:.4f}).")
            figs.append((name, kind, fig, ax, data, cap, h_mark))
    # each figure scales to its own data (a standalone figure, not a column of a grid)
    index = []
    for name, kind, fig, ax, data, cap, hs in figs:
        ax.set_title(gate_title(kind, args))
        P.title(fig, f"δ₀ = {P.fmt(args.delta0)}, λ = {P.fmt(args.lam)}" + (f", {extra}" if extra else ""))
        P.fig_legend(fig, handles=hs)
        P.caption(fig, cap)
        stem = f"{name}_{kind}"
        P.save(fig, os.path.join(fig_dir, stem), index=index, family=name, cell=kind)
        np.savez_compressed(os.path.join(dat_dir, stem + ".npz"), **{k: np.asarray(v) for k, v in data.items()})
    P.write_index(fig_dir, index)
    return fig_dir, dat_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--D", type=int, default=None, help="input dimension (default 4N)")
    ap.add_argument("--m", type=int, default=8, help="number of elements")
    ap.add_argument("--s", type=int, default=3, help="elements per task (m ≥ 2s)")
    ap.add_argument("--f", type=float, default=0.1, help="gate density, n̄ = fN (random and element gates)")
    ap.add_argument("--sigma-b", type=float, default=0.5, help="log-normal spread of the amplitudes b_e")
    ap.add_argument("--gate", nargs="+", choices=TO.GATES, default=list(TO.GATES))
    ap.add_argument("--beta", type=float, default=1.0, help="structure of the element gate (1: no noise)")
    ap.add_argument("--lam", type=float, default=4.0, help="learning per task λ (clock (ii))")
    ap.add_argument("--n-s", type=int, default=40, help="steps per task")
    ap.add_argument("--delta0", type=float, default=0.0, help="readout imbalance kept by the projection")
    ap.add_argument("--sigma0", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(_path.ROOT, "results", "two_task"))
    args = ap.parse_args()
    if args.m < 2 * args.s:
        ap.error("need m ≥ 2s so that task 2 can share no element")
    nbar = max(1, int(round(args.f * args.N)))
    if "element" in args.gate and nbar > args.s * (args.N // args.m):
        ap.error(f"element gate: n̄ = {nbar} exceeds the s pools of the task ({args.s} × {args.N // args.m} units)")

    t0 = time.time()
    print(f"run_two_task: N={args.N} m={args.m} s={args.s} f={args.f:g} σb={args.sigma_b:g} λ={args.lam:g} "
          f"n_s={args.n_s} δ0={args.delta0:g} gates={args.gate} β={args.beta:g} seeds={args.seeds}")
    res = []
    for sd in range(args.seeds):
        res.append(run_seed(sd, args))
        print(f"  seed {sd} done ({time.time() - t0:.1f} s)")

    # the closed form against the key-held runs.  Per seed they differ by the fluctuation of the untrained output
    # (|Θ̂⊥(0)|²/D = σ₀²ā²/n̄ only on average at finite D, and ā² = δ₀ + σ₀²), so the test is the seed mean of the
    # difference against its standard error: the closed form is the mean of the key-held model.
    worst = (0.0, 0.0, "")
    for kind in args.gate:
        for i in range(args.s + 1):
            for j in (0, 1):
                for k, stp in ((0, 0), (1, args.n_s), (2, -1)):
                    for q, qi in (("E", 0), ("x", 1)):
                        d = np.array([r[kind]["kh"][i][stp, j, qi] - r[kind]["closed"][i][f"{q}{j + 1}_{k}"] for r in res])
                        se_d = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
                        z = abs(d.mean()) / se_d if se_d > 1e-9 else 0.0
                        if z > worst[1]:
                            worst = (d.mean(), z, f"{kind}, {args.s - i} shared, {q}{j + 1} at {('start', 'switch', 'end')[k]}")
    print(f"\nkey-held runs against the D → ∞ closed form (keyheld_closed): largest seed-mean deviation "
          f"{worst[0]:+.4f} = {worst[1]:.1f} s.e. ({worst[2]})")

    cell = f"N{args.N}_m{args.m}_s{args.s}_f{args.f:g}_sb{args.sigma_b:g}_lam{args.lam:g}_d{args.delta0:g}" + \
           (f"_beta{args.beta:g}" if args.beta != 1 else "")
    rows = table(res, args, os.path.join(args.out, "tables", f"two_task_{cell}.csv"))
    print(f"\n{'gate':<9}{'o':>3}{'ρ':>7}  {'quantity':<44}{'theory':>9}{'sim':>9}{'± s.e.':>8}{'error':>9}")
    for r in rows:
        print(f"{r['gate']:<9}{r['shared']:>3}{r['rho']:>7.3f}  {r['quantity']:<44}{r['theory']:>9.4f}"
              f"{r['simulation']:>9.4f}{r['sim_se']:>8.4f}{r['error']:>+9.4f}")
    fig_dir, dat_dir = figures(res, args, cell)
    print(f"\nfigures: {fig_dir} (INDEX.md)\nfigure data: {dat_dir}\ntable:  {os.path.join(args.out, 'tables', f'two_task_{cell}.csv')}\n"
          f"wall time {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
