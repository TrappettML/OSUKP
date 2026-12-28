"""``Errors``, the equation-against-simulation table every script prints, saves and draws, and the one-axis figure
helpers around it (``new_fig``, ``finish``, ``line_handle``, ``band``, ``write_text``).

From ``knapsack_experiment/pool_settling/scripts/common.py`` of the SteadyStateCL code.  Error always means
simulated − theory; in an error figure a point is one seed and a short bar the median of the points beside it.
Every figure made here is its own file with a single axis: no subplots.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

from sscl_core import plotting as P

COLOR = P.COLORS["blue"]
PANEL = (6.4, 3.0)
#: characters the figure font lacks → mathtext; an experiment extends this list in its ``scripts/common.py``
GLYPHS = [("𝒫", r"$\mathcal{P}$"), ("Π", r"$\Pi$"), ("ι", r"$\iota$"), ("n₀", r"$n_0$"), ("σ₀", r"$\sigma_0$"),
          ("σ_b", r"$\sigma_b$"), ("û", r"$\hat u$"), ("Ω", r"$\Omega$"), ("ε", r"$\varepsilon$")]


def write_text(path: str, lines: Sequence[str], log=print) -> str:
    """Print ``lines`` and write them to ``path``."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    text = "\n".join(lines)
    log(text)
    with open(path, "w") as fh:
        fh.write(text + "\n")
    return path


def fig_dir(d: str) -> str:
    out = os.path.join(d, "figures")
    os.makedirs(out, exist_ok=True)
    return out


def new_fig(panel=PANEL, extra_w: float = 0.0):
    """A figure with one axis (never subplots)."""
    fig, axes = P.grid(1, 1, panel=panel, extra_w=extra_w)
    return fig, axes[0, 0]


def glyphs(text: str) -> str:
    """Characters the figure font lacks, as mathtext."""
    for a, b in GLYPHS:
        text = text.replace(a, b)
    return text


def finish(fig, path: str, title: str = "", caption: str = "", handles=None, data: Optional[dict] = None) -> str:
    """Title, caption, the legend row, save ``<path>.png`` (and ``<path>.npz`` when ``data`` is given)."""
    if title:
        P.title(fig, glyphs(title))
    if caption:
        P.caption(fig, glyphs(caption))
    if handles:
        P.fig_legend(fig, handles=list(handles))
    return P.save(fig, path, data)


def line_handle(label: str, color="k", ls="-", marker=None, lw=None):
    return Line2D([], [], color=color, ls=ls if marker is None or ls != "-" else "none", marker=marker,
                  lw=P.LW_TRACE if lw is None else lw, label=glyphs(label))


def band(ax, x, mean, se, **style):
    """A seed-mean trace with its ±1 s.e. band."""
    ax.plot(x, mean, **style)
    if np.any(np.asarray(se) > 0):
        ax.fill_between(x, mean - se, mean + se, color=style.get("color", "k"), alpha=P.ALPHA_BAND, lw=0)


class Errors:
    """The table every script prints, saves and draws: one row per comparison of a simulated number with an equation.

    ``add(eq, what, theory, sim)``: ``eq`` names the equation (its label in the write-up, or the README's item), ``sim``
    a number or the per-seed values, ``theory`` a number or one value per seed.  error = simulated − theory; relative
    where the theory is not zero.  ``save`` writes ``<path>.txt`` and draws the rows (``figures``): one row per
    comparison, one point per seed, a bar at the median.
    """

    def __init__(self, title: str = ""):
        self.title, self.rows, self.vals = title, [], []

    def add(self, eq: str, what: str, theory, sim, se=None, fig: bool = True) -> None:
        sims = np.atleast_1d(np.asarray(sim, float)).ravel()
        th = np.asarray(theory, float).ravel()
        if th.size not in (0, 1, sims.size):
            raise ValueError(f"{what}: {th.size} theory values for {sims.size} simulated; give one, or one per seed")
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
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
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
        fig, ax = new_fig(panel=(3.6, max(1.2, 0.24 * n + 0.3)), extra_w=lab_in)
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
