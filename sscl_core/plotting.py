"""Figure standard: the only style file.

Inspection figures: PNG only, sized by panel (2.6 in × 2.0 in) so every
panel is legible at 100 % zoom, one style for every figure.  No script sets
``rcParams`` or picks a colour itself; everything comes from here.

The generic part of ``sscl_core/plotting.py`` of the SteadyStateCL code: style, ``grid``, ``title``, ``caption``,
``fig_legend``, ``save`` with its legibility checks, and the drawing helpers.  What was bound to that project's
readouts, model ladder and κ was left behind; ``COLORS`` is the same Okabe–Ito palette, unassigned.
"""
from __future__ import annotations

import logging
import os
import textwrap
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogFormatterMathtext, LogLocator, MaxNLocator, NullFormatter, NullLocator  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# colour (bind a colour to a condition, never to its rank in a figure)
# ---------------------------------------------------------------------------
#: Okabe–Ito, colour-blind safe; give each condition of an experiment one of these in its ``scripts/common.py``
COLORS = {"blue": "#0072B2", "sky": "#56B4E9", "vermillion": "#D55E00", "orange": "#E69F00", "green": "#009E73",
          "purple": "#CC79A7", "yellow": "#F0E442", "black": "#000000"}
#: one sequential blue for width N when it is a trace rather than a column (light → dark)
N_SHADES = ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"]
GREY_REF, GREY_BURNIN, GREY_CAPTION, GREY_NA, RED_FLAG = "0.4", "0.92", "0.3", "0.85", "#CC0000"
#: line widths (layering bottom → top)
LW_REF, LW_OVERLAY, LW_TRACE, LW_MEAN, LW_EVENT = 0.8, 0.6, 1.6, 2.2, 0.8
ALPHA_TASK, ALPHA_SEED, ALPHA_BAND = 0.08, 0.5, 0.2
PANEL = (2.6, 2.0)          # inches, w × h
MAX_COLS = 6
FS_MIN = 8
MIN_BOX_N = 10              # a box summarises a distribution only from this many values
#: inches reserved above the panels: suptitle, one caption line, one legend row
_TITLE_IN, _CAPTION_LINE_IN, _LEGEND_IN, _PAD_IN = 0.28, 0.16, 0.30, 0.06
_BOTTOM_IN = 1.3            # room under the panels for tick labels and x-labels
_CHAR_IN = 0.07             # ≈ width of one 9-pt DejaVu Sans character


def fmt(v) -> str:
    """Parameter value as text: ``4`` not ``4.0``, ``0.5`` not ``0.50``; a numeric string is formatted too, other strings pass through."""
    if isinstance(v, str):
        try:
            return f"{float(v):g}"
        except ValueError:
            return v
    return f"{float(v):g}"


def fmt2(v) -> str:
    """Figure-level number to 2 significant figures (a colour limit, a fitted slope)."""
    if not np.isfinite(v):
        return "n/a"
    return f"{float(v):.2g}"


def apply_style() -> None:
    """Set the rcParams (called once at import)."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "axes.titlesize": 10, "figure.titlesize": 11, "figure.titleweight": "bold",
        "mathtext.fontset": "dejavusans",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.which": "major", "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.formatter.useoffset": False, "axes.xmargin": 0.05, "axes.ymargin": 0.05,
        "legend.frameon": False, "lines.linewidth": LW_TRACE, "lines.markersize": 4.5,
        "savefig.dpi": 150, "figure.dpi": 100,
        "hatch.linewidth": 0.6,
    })


apply_style()


# ---------------------------------------------------------------------------
# figure construction and saving
# ---------------------------------------------------------------------------
def _title_in(fig) -> float:
    """Inches of the suptitle band (grows with a wrapped title)."""
    return _TITLE_IN + 0.19 * (fig._mup.get("title_lines", 1) - 1)


def _top_in(fig) -> float:
    """Inches reserved above the panels for the current title lines, caption lines and legend rows."""
    return _title_in(fig) + _CAPTION_LINE_IN * fig._mup["caption_lines"] + _LEGEND_IN * fig._mup.get("legend_rows", 1) + _PAD_IN


def _relayout(fig) -> None:
    """Re-reserve the top band after the caption line count changed (grows the figure, never the panels shrink)."""
    w, h = fig.get_size_inches()
    top = _top_in(fig)
    h_new = fig._mup["panel_h"] + _BOTTOM_IN + top
    if abs(h_new - h) > 1e-6:
        fig.set_size_inches(w, h_new)
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - top / h_new))
    if fig._suptitle is not None:
        fig._suptitle.set_y(1 - 0.06 / h_new)
    if fig._mup.get("caption") is not None:
        fig._mup["caption"].set_y(1 - _title_in(fig) / h_new)
    if fig._mup.get("legend") is not None:
        y = 1 - (_title_in(fig) + _CAPTION_LINE_IN * fig._mup["caption_lines"] + _PAD_IN) / h_new
        fig._mup["legend"].set_bbox_to_anchor((0.5, y))


def grid(nrows: int, ncols: int, sharex="col", sharey="row", panel=PANEL, extra_w: float = 0.0, **kw):
    """``plt.subplots`` at a fixed physical size per panel, constrained layout, ≤ 4 ticks per linear axis.

    The top band (suptitle, caption, one legend row) is reserved so nothing
    drawn there overlaps the panels.

    Parameters
    ----------
    nrows, ncols : int
        Figures wider than ``MAX_COLS`` panels should be split (see ``col_chunks``);
        a warning is issued here and again by ``save``.
    sharex, sharey : bool or {"col", "row", "all"}
    panel : (w, h) inches of one panel
    extra_w : float
        Extra figure width in inches (room for a colorbar).
    **kw
        Passed to ``plt.subplots``.

    Returns
    -------
    (fig, axes)
        ``axes`` always a 2-D array (``squeeze=False``).
    """
    if ncols > MAX_COLS:
        warnings.warn(f"figure has {ncols} columns (> {MAX_COLS}); split it instead of shrinking panels")
    w, h = panel
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols + 1.4 + extra_w, h * nrows + _BOTTOM_IN),
                             sharex=sharex, sharey=sharey, squeeze=False, layout="constrained", **kw)
    fig._mup = {"caption_lines": 1, "panel_h": h * nrows, "caption": None, "legend": None}
    _relayout(fig)
    for ax in axes.ravel():
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    return fig, axes


def col_chunks(items, n: int = MAX_COLS) -> list:
    """Split a column list into chunks of at most ``n`` (one figure per chunk)."""
    items = list(items)
    return [items[i:i + n] for i in range(0, len(items), n)] or [[]]


def logaxis(ax, axis: str = "x") -> None:
    """Log scale with ``LogLocator(numticks=4)`` and plain ``10^k`` labels.

    Parameters
    ----------
    ax : matplotlib Axes
    axis : {"x", "y"}
    """
    a = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    a.set_major_locator(LogLocator(base=10, numticks=4))
    a.set_major_formatter(LogFormatterMathtext())
    a.set_minor_formatter(NullFormatter())


def discrete_ticks(ax, values, axis: str = "x") -> None:
    """Ticks at exactly the given values with plain labels (an axis carrying ≤ 6 discrete values).

    Works on linear and log axes alike; minor ticks are removed.

    Parameters
    ----------
    ax : matplotlib Axes
    values : sequence of numbers
    axis : {"x", "y"}
    """
    a = ax.xaxis if axis == "x" else ax.yaxis
    vals = sorted({float(v) for v in values})
    a.set_major_locator(FixedLocator(vals))
    a.set_major_formatter(FuncFormatter(lambda v, _pos: fmt(v)))
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())


def sym_limits(axes, values, floor: float, clip: float | None = None, axis: str = "y") -> float:
    """One symmetric range for every axes in ``axes`` from the pooled finite values.

    Parameters
    ----------
    axes : iterable of Axes
    values : array-like
        Everything plotted on those axes.
    floor : float
        The range is at least ±floor (so a threshold band stays visible).
    clip : float, optional
        The range is at most ±clip; callers draw out-of-range values at the edge (``edge_markers``).
    axis : {"y", "x"}

    Returns
    -------
    float
        The half-range applied.
    """
    v = np.asarray(values, float).ravel()
    v = v[np.isfinite(v)]
    lim = max(float(floor), float(np.abs(v).max()) * 1.08) if len(v) else float(floor)
    if clip is not None:
        lim = min(lim, float(clip))
    for ax in np.ravel(axes):
        (ax.set_ylim if axis == "y" else ax.set_xlim)(-lim, lim)
    return lim


def _text_fits(fig, t) -> bool:
    """Whether a Text's rendered box lies inside the figure canvas."""
    try:
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    except Exception:
        return True
    fb = fig.bbox
    return bb.x0 >= fb.x0 - 1 and bb.x1 <= fb.x1 + 1 and bb.y0 >= fb.y0 - 1 and bb.y1 <= fb.y1 + 1


def _drawn_texts(fig) -> list:
    """Every Text that will actually be drawn: figure texts, titles, axis labels, legends and the tick labels in view."""
    out = list(fig.texts)
    if fig._suptitle is not None:
        out.append(fig._suptitle)
    for leg in fig.legends:
        out += list(leg.get_texts())
    for ax in fig.axes:
        out += [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label] + list(ax.texts)
        if ax.get_legend() is not None:
            out += list(ax.get_legend().get_texts())
        for axis in (ax.xaxis, ax.yaxis):
            ticks = axis._update_ticks() if hasattr(axis, "_update_ticks") else axis.get_major_ticks()
            for tick in ticks:
                for lab in (tick.label1, tick.label2):
                    if lab.get_visible():
                        out.append(lab)
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def _check(fig) -> None:
    """Figure-level checks; each failure is a warning."""
    if fig._suptitle is None:
        warnings.warn("figure without a suptitle")
    panels = [ax for ax in fig.axes if ax.get_subplotspec() is not None]
    cols = {round(ax.get_position().x0, 3) for ax in panels}
    if len(cols) > MAX_COLS:
        warnings.warn(f"figure is {len(cols)} panels wide (> {MAX_COLS})")
    w_in = fig.get_size_inches()[0]
    for ax in panels:
        if ax.get_position().width * w_in < 2.0 - 1e-6 and not getattr(ax, "_mup_narrow_ok", False):
            warnings.warn("panel narrower than 2 in")
            break
    for ax in fig.axes:
        for a, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            if isinstance(a.get_major_locator(), FixedLocator):      # discrete / categorical axis
                continue
            ticks = [t for t in a.get_majorticklocs() if min(lim) <= t <= max(lim)]
            if len(ticks) > 6:
                warnings.warn(f"axis with {len(ticks)} ticks (> 6)")
                break
    texts = _drawn_texts(fig)
    for t in texts:
        if t.get_fontsize() < FS_MIN:
            warnings.warn(f"text smaller than {FS_MIN} pt: {t.get_text()[:30]!r}")
            break
    for t in texts:
        if not _text_fits(fig, t):
            warnings.warn(f"text extends past the figure edge: {t.get_text()[:30]!r}")
            break
    for ax in panels:
        if ax.get_legend() is not None:
            warnings.warn("legend inside an axes (use fig_legend)")
            break
    for ax in panels:
        if getattr(ax, "_mup_na", False) or getattr(ax, "_mup_no_const_check", False):
            continue
        ys = [np.asarray(l.get_ydata(), float) for l in ax.get_lines()
              if l.get_zorder() >= 2 and len(l.get_xdata()) >= 3]
        ys = [y[np.isfinite(y)] for y in ys]
        ys = [y for y in ys if len(y) >= 3]
        if ys and all(np.ptp(y) == 0 for y in ys):
            warnings.warn("panel whose plotted values are all identical (should be an n/a slot)")
            break


def save(fig, path: str, figdata: dict | None = None, index: list | None = None,
         family: str = "", cell: str = "") -> str:
    """Save ``<path>.png`` (never ``bbox_inches="tight"``), run the legibility checks and close the figure.

    Parameters
    ----------
    fig : matplotlib Figure
    path : str
        Stem without extension; directories are created.
    figdata : dict, optional
        Arrays actually plotted; written to ``<path>.npz`` when given (``--save-figdata``).
    index : list, optional
        ``INDEX.md`` rows; ``(family, cell, file)`` is appended.
    family, cell : str

    Returns
    -------
    str
        The PNG path.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    for ax in fig.axes:
        for axis_name, a in (("x", ax.xaxis), ("y", ax.yaxis)):
            if a.get_scale() == "log" and not isinstance(a.get_major_locator(), (LogLocator, FixedLocator)):
                logaxis(ax, axis_name)
    fig.canvas.draw()          # final tick positions and text extents for the checks
    _check(fig)
    out = path + ".png"
    fig.savefig(out)
    plt.close(fig)
    if figdata:
        np.savez_compressed(path + ".npz", **{k: np.asarray(v) for k, v in figdata.items()})
    if index is not None:
        index.append((family, cell, os.path.relpath(out, os.path.dirname(os.path.dirname(path)))))
    return out


def write_index(fig_dir: str, index: list) -> None:
    """Write ``figures/INDEX.md``: one line per figure (family, cell, file).

    Parameters
    ----------
    fig_dir : str
    index : list of (family, cell, file)
    """
    os.makedirs(fig_dir, exist_ok=True)
    with open(os.path.join(fig_dir, "INDEX.md"), "w") as f:
        f.write("| family | cell | file |\n|---|---|---|\n")
        for fam, cell, path in sorted(index):
            f.write(f"| {fam} | {cell} | `{path}` |\n")


# ---------------------------------------------------------------------------
# titles, captions, names, legends
# ---------------------------------------------------------------------------
_GREEK = {"κ": r"$\kappa$", "δ₀": r"$\delta_0$", "λ": r"$\lambda$", "η": r"$\eta$", "ρ": r"$\rho$", "β": r"$\beta$"}


def mathify(s: str) -> str:
    """Replace Greek letters in a label by mathtext (fonts lack the subscript glyph)."""
    for k, v in _GREEK.items():
        s = s.replace(k, v)
    return s


def title(fig, text: str) -> None:
    """One bold ``suptitle`` stating the cell in words, e.g. ``m = 8, s = 3, δ₀ = 0, λ = 4``; wraps at commas.

    Parameters
    ----------
    fig : matplotlib Figure
    text : str
        Comma-separated fields; Greek letters outside ``$…$`` are converted by ``mathify``.
    """
    parts = [mathify(p) for p in text.split(", ")] if text else []
    w, h = fig.get_size_inches()
    # wrap at commas, greedily, when the bold 11-pt title would overrun the figure (≈ 0.095 in per character)
    width = lambda t: len(t.replace("$", "").replace("\\", "")) * 0.095
    lines = []
    for part in parts:
        if lines and width(lines[-1] + ", " + part) <= w - 0.3:
            lines[-1] += ", " + part
        else:
            lines.append(part)
    out = ",\n".join(lines) if lines else " "
    fig._mup["title_lines"] = out.count("\n") + 1
    fig.suptitle(out, y=1 - 0.06 / h, va="top", linespacing=1.1)
    _relayout(fig)


def caption(fig, text: str) -> None:
    """One caption under the suptitle (9 pt, grey) saying what overlays and bands are; wraps to the figure width.

    Parameters
    ----------
    fig : matplotlib Figure
    text : str
    """
    w = fig.get_size_inches()[0]
    # a mathtext span must not be split across lines (unbalanced $ renders literally): protect its spaces while wrapping
    NBSP = "\u00a0"
    parts = text.split("$")
    protected = "$".join(p.replace(" ", NBSP) if i % 2 else p for i, p in enumerate(parts))
    lines = [l.replace(NBSP, " ") for l in textwrap.wrap(protected, width=max(20, int((w - 0.4) / _CHAR_IN)))]
    if fig._mup.get("caption") is not None:
        fig._mup["caption"].remove()
    fig._mup["caption_lines"] = max(1, len(lines))
    h = fig.get_size_inches()[1]
    fig._mup["caption"] = fig.text(0.5, 1 - _title_in(fig) / h, mathify("\n".join(lines)), ha="center", va="top",
                                   fontsize=9, color=GREY_CAPTION, linespacing=1.15)
    _relayout(fig)


def label_cols_N(axes, Ns) -> None:
    """Title the top row of a panel grid ``N = …``.

    Parameters
    ----------
    axes : 2-D array of Axes
    Ns : sequence of int
    """
    for ax, N in zip(np.atleast_2d(axes)[0], Ns):
        ax.set_title(f"N = {fmt(N)}")


def n_shade(i: int, n: int) -> str:
    """Colour for the i-th of n widths (light for small N, dark for large)."""
    return N_SHADES[int(round(i * (len(N_SHADES) - 1) / max(n - 1, 1)))]


def n_handles(Ns) -> list:
    """Legend handles for width traces in ``N_SHADES``."""
    return [Line2D([], [], color=n_shade(i, len(Ns)), lw=LW_TRACE, label=f"N = {fmt(N)}") for i, N in enumerate(Ns)]


def row_rule(fig, axes, row: int) -> None:
    """Thin grey rule across the figure between panel rows ``row − 1`` and ``row`` (drawn after layout)."""
    fig.canvas.draw()
    above = axes[row - 1, 0].get_position()
    below = axes[row, 0].get_position()
    y = (above.y0 + below.y1) / 2
    x0 = min(ax.get_position().x0 for ax in axes[row])
    x1 = max(ax.get_position().x1 for ax in axes[row])
    fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure, color=GREY_REF, lw=LW_REF))


def fig_legend(fig, handles=None, styles=None):
    """The figure's one legend: a single row above the panels, below the caption; wraps into rows when too wide.

    Parameters
    ----------
    fig : matplotlib Figure
    handles : list of Line2D, optional
    styles : list of (linestyle, label), optional
        Extra black handles when line style carries a meaning.

    Returns
    -------
    matplotlib Legend
    """
    hs = list(handles or [])
    for ls, lab in (styles or []):
        hs.append(Line2D([], [], color="k", ls=ls, lw=1.2, label=lab))
    if fig._mup.get("legend") is not None:
        fig._mup["legend"].remove()
    # wrap into rows when the handles do not fit the figure width (handle ≈ 0.35 in + text + spacing)
    w = fig.get_size_inches()[0]
    widths = [0.35 + _CHAR_IN * len(h.get_label()) + 0.25 for h in hs]
    ncol = max(1, len(hs))
    while ncol > 1 and sum(sorted(widths, reverse=True)[:ncol]) > w - 0.4:
        ncol -= 1
    fig._mup["legend_rows"] = int(np.ceil(len(hs) / ncol)) if hs else 1
    leg = fig.legend(handles=hs, loc="upper center", ncol=ncol, frameon=False, fontsize=9,
                     handlelength=2.2, columnspacing=1.2, handletextpad=0.5, borderaxespad=0.0, labelspacing=0.3)
    fig._mup["legend"] = leg
    _relayout(fig)
    return leg


# ---------------------------------------------------------------------------
# drawing helpers
# ---------------------------------------------------------------------------


def band(ax, x, lo, hi, color: str, alpha: float = ALPHA_BAND, **kw) -> None:
    """``fill_between`` with no edge, skipping entries where ``lo`` or ``hi`` is NaN.

    Parameters
    ----------
    ax : matplotlib Axes
    x, lo, hi : array-like
    color : str
    alpha : float
    """
    x, lo, hi = (np.asarray(v, float) for v in (x, lo, hi))
    ok = np.isfinite(lo) & np.isfinite(hi)
    if ok.any():
        ax.fill_between(x[ok], lo[ok], hi[ok], color=color, alpha=alpha, lw=0, zorder=3, **kw)


def ref_line(ax, value: float = 0.0, axis: str = "y") -> None:
    """Reference line (ratio = 1, slope = 0, …) in grey, drawn below the data.

    Parameters
    ----------
    ax : matplotlib Axes
    value : float
    axis : {"y", "x"}
    """
    (ax.axhline if axis == "y" else ax.axvline)(value, color=GREY_REF, lw=LW_REF, zorder=1)


def event_line(ax, x: float) -> None:
    """Dotted black vertical line marking an event (the half boundary)."""
    ax.axvline(x, color="k", ls=":", lw=LW_EVENT, zorder=1)


def shade_burnin(ax, T_burn: int, T_meas: int, scale: float = 1.0) -> None:
    """Grey the burn-in window and mark the half boundary of the measurement window.

    Parameters
    ----------
    ax : matplotlib Axes
    T_burn, T_meas : int
    scale : float
        Multiplies task indices (κ²/N to draw the axis in lifetimes).
    """
    ax.axvspan(0, T_burn * scale, color=GREY_BURNIN, lw=0, zorder=0)
    event_line(ax, (T_burn + T_meas / 2) * scale)


def zero_band(ax, lo: float, hi: float, axis: str = "y") -> None:
    """Grey band (``GREY_BURNIN``) between ``lo`` and ``hi`` plus a grey zero line (a threshold).

    Parameters
    ----------
    ax : matplotlib Axes
    lo, hi : float
    axis : {"y", "x"}
    """
    (ax.axhspan if axis == "y" else ax.axvspan)(lo, hi, color=GREY_BURNIN, lw=0, zorder=0)
    ref_line(ax, 0.0, axis)


def na_slot(ax, reason: str, x: float | None = None, width: float = 0.8) -> None:
    """Hatch a not-applicable slot and print why.

    Parameters
    ----------
    ax : matplotlib Axes
    reason : str
        Printed at 8 pt (rotated when the slot is a column).
    x : float, optional
        Data x of a column slot; ``None`` hatches the whole panel.
    width : float
        Column slot width in data units.
    """
    if x is None:
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, hatch="///", fc="white", ec=GREY_NA, lw=0, zorder=0.5))
        ax.text(0.5, 0.5, reason, transform=ax.transAxes, ha="center", va="center", fontsize=FS_MIN, color=GREY_CAPTION, zorder=6)
        ax.grid(False)
        ax._mup_na = True
    else:
        ax.axvspan(x - width / 2, x + width / 2, hatch="///", fc="white", ec=GREY_NA, lw=0, zorder=0.5)
        ax.text(x, 0.5, reason, transform=ax.get_xaxis_transform(), ha="center", va="center", rotation=90,
                fontsize=FS_MIN, color=GREY_CAPTION, zorder=6)


def flag_mark(ax, x: float, y: float, width: float = 0.8) -> None:
    """Mark a flagged cell: light red strip behind it and a red ring round its point; the marker keeps its colour.

    Parameters
    ----------
    ax : matplotlib Axes
    x, y : float
    width : float
        Strip width in data units.
    """
    ax.axvspan(x - width / 2, x + width / 2, color=RED_FLAG, alpha=0.12, lw=0, zorder=0.6)
    if np.isfinite(y):
        ax.plot([x], [y], "o", ms=9, mfc="none", mec=RED_FLAG, mew=1.0, zorder=6, scaley=False)


def edge_markers(ax, x, y, axis: str = "y") -> None:
    """Draw ▲/▼ at the axis edge for values beyond the current limits, with the value printed.

    Call after the limits are final.

    Parameters
    ----------
    ax : matplotlib Axes
    x, y : array-like
    axis : {"y"}
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    lo, hi = ax.get_ylim()
    pad = 0.04 * (hi - lo)
    for xi, yi in zip(x, y):
        if not np.isfinite(yi):
            continue
        if yi > hi:
            ax.plot([xi], [hi - pad], "^", color=GREY_CAPTION, ms=5, zorder=6, scaley=False, clip_on=False)
            ax.text(xi, hi - 2.2 * pad, fmt2(yi), ha="center", va="top", fontsize=FS_MIN, color=GREY_CAPTION, zorder=6)
        elif yi < lo:
            ax.plot([xi], [lo + pad], "v", color=GREY_CAPTION, ms=5, zorder=6, scaley=False, clip_on=False)
            ax.text(xi, lo + 2.2 * pad, fmt2(yi), ha="center", va="bottom", fontsize=FS_MIN, color=GREY_CAPTION, zorder=6)


def block_mean(x, Y, w: int, cuts=()):
    """Mean over blocks of ``w`` consecutive tasks and over the rows of ``Y``, with the s.e. over the block's values.

    Blocks never straddle a cut (end of burn-in, half boundary).

    Parameters
    ----------
    x : (T,) array
    Y : (n_rows, T) array
        One row per seed (NaN allowed).
    w : int
        Block width in tasks (≥ 1).
    cuts : sequence of int
        Task indices where a new block must start.

    Returns
    -------
    (xb, mean, se) arrays of length n_blocks
        ``xb`` the mean x of the block; ``se`` NaN for a block with one value.
    """
    x = np.asarray(x, float)
    Y = np.atleast_2d(np.asarray(Y, float))
    T = x.shape[0]
    bounds = sorted({0, T, *[int(c) for c in cuts if 0 < c < T]})
    xb, mb, sb = [], [], []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        for s in range(lo, hi, max(1, int(w))):
            e = min(s + max(1, int(w)), hi)
            vals = Y[:, s:e].ravel()
            vals = vals[np.isfinite(vals)]
            xb.append(x[s:e].mean())
            mb.append(vals.mean() if len(vals) else np.nan)
            sb.append(vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else np.nan)
    return np.array(xb), np.array(mb), np.array(sb)


def overlay(ax, X, Y, color: str, cmap=None, median_color: str = "k"):
    """Thin per-row lines + median + 10–90 % band in one call.

    Parameters
    ----------
    ax : matplotlib Axes
    X : (n,) x values
    Y : (m, n) one row per task (or seed)
    color : str
        Band colour (the readout's).
    cmap : str, optional
        Colormap for the row index (``viridis`` for task number); ``color`` otherwise.
    median_color : str
        Median line colour: black when the panel summarises one readout,
        the readout colour when several share a panel.

    Returns
    -------
    (n,) array
        The median.
    """
    Y = np.asarray(Y, float)
    cm = plt.get_cmap(cmap) if cmap else None
    for k, y in enumerate(Y):
        ax.plot(X, y, color=cm(k / max(len(Y) - 1, 1)) if cm else color, lw=LW_OVERLAY, alpha=ALPHA_TASK, zorder=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med, lo, hi = np.nanmedian(Y, 0), np.nanpercentile(Y, 10, 0), np.nanpercentile(Y, 90, 0)
    band(ax, X, lo, hi, color)
    ax.plot(X, med, color=median_color, lw=LW_MEAN, zorder=5)
    return med


def dumbbell(ax, x, y0: float, y1: float, se: float, color: str, flagged: bool = False, hollow: bool = False) -> None:
    """Open circle at ``y0``, filled circle at ``y1``, joined, ±3 s.e. error bars; ``flag_mark`` when flagged.

    Parameters
    ----------
    ax : matplotlib Axes
    x : float
        Categorical position.
    y0, y1, se : float
    color : str
    flagged : bool
    hollow : bool
        Hollow half-1 marker (ungated readouts).
    """
    ax.errorbar([x, x], [y0, y1], yerr=3 * se, fmt="none", ecolor=GREY_REF, elinewidth=LW_REF, zorder=2)
    ax.plot([x, x], [y0, y1], color=color, lw=LW_TRACE, zorder=3)
    ax.plot(x, y0, "o", mfc="white", mec=color, ms=4.5, zorder=4)
    ax.plot(x, y1, "o", mfc="white" if hollow else color, mec=color, ms=4.5, zorder=4)
    if flagged:
        flag_mark(ax, x, y1)


def cell_ticks(ax, cells, labels: bool = True) -> None:
    """Nested horizontal labels for a categorical (κ, δ₀, λ) cell axis.

    Every tick shows λ; the first cell of each δ₀ group adds ``δ₀ = …`` on
    a second line and the first cell of each κ group adds ``κ = …`` on a
    third; κ groups are separated by a thin grey rule.

    Parameters
    ----------
    ax : matplotlib Axes
    cells : list of (kappa_label, delta0, lam), in plotting order
    labels : bool
        Write the labels (bottom row only).
    """
    n = len(cells)
    ax.set_xticks(range(n))
    multi_k = len({c[0] for c in cells}) > 1
    labs = []
    for i, (k, d, l) in enumerate(cells):
        s = fmt(l)
        if i == 0 or cells[i - 1][:2] != (k, d):
            s += "\n" + rf"$\delta_0$={fmt(d)}"
        if multi_k and (i == 0 or cells[i - 1][0] != k):
            s += "\n" + rf"$\kappa$={'√N' if k == 'sqrtN' else fmt(k)}"
        if i > 0 and cells[i - 1][0] != k:
            ax.axvline(i - 0.5, color=GREY_REF, lw=LW_REF, zorder=1)
        labs.append(s)
    ax.set_xticklabels(labs if labels else [], fontsize=FS_MIN)
    ax.set_xlim(-0.6, n - 0.4)
    ax.grid(False, axis="x")
    if labels:
        ax.set_xlabel(r"$\lambda$ (per cell)")


def heat_map(ax, colour, text, row_vals, col_vals, cmap="RdBu_r", vmin=None, vmax=None, text_fmt=None, outline=None):
    """``imshow`` of a (rows × columns) grid with a value printed in every cell.

    Parameters
    ----------
    ax : matplotlib Axes
    colour : (n_row, n_col) array
        The colour of each cell; NaN cells are hatched ``GREY_NA`` (missing).
    text : (n_row, n_col) array or None
        What to print in each cell: numbers go through ``text_fmt``, strings
        are printed as they are, NaN / empty prints nothing.
    row_vals, col_vals : sequences
        Tick labels (through ``fmt``); rows run upward (``origin="lower"``).
    cmap : str
    vmin, vmax : float, optional
        Fixed colour limits (the same in every figure); default the data range.
    text_fmt : callable, optional
        Text of a numeric cell (default ``fmt2``).
    outline : (n_row, n_col) bool array, optional
        Cells drawn with a black box.

    Returns
    -------
    matplotlib AxesImage
    """
    colour = np.asarray(colour, float)
    text_fmt = text_fmt or fmt2
    finite = colour[np.isfinite(colour)]
    lo = float(np.min(finite)) if vmin is None and len(finite) else (vmin if vmin is not None else 0.0)
    hi = float(np.max(finite)) if vmax is None and len(finite) else (vmax if vmax is not None else 1.0)
    if hi <= lo:
        hi = lo + 1.0
    im = ax.imshow(np.where(np.isfinite(colour), colour, lo), cmap=cmap, vmin=lo, vmax=hi, origin="lower", aspect="auto", zorder=1)
    cm = plt.get_cmap(cmap)
    for (a, b), v in np.ndenumerate(colour):
        if not np.isfinite(v):
            ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, hatch="///", fc="white", ec=GREY_NA, lw=0, zorder=2))
            tc = GREY_CAPTION
        else:
            r, g, bl, _ = cm((v - lo) / (hi - lo))
            tc = "white" if 0.299 * r + 0.587 * g + 0.114 * bl < 0.5 else "k"
        if outline is not None and np.asarray(outline)[a, b]:
            ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, ec="k", lw=LW_TRACE, zorder=3))
        if text is None:
            continue
        t = np.asarray(text, object)[a, b]
        if isinstance(t, str):
            label = t
        else:
            label = "" if t is None or not np.isfinite(float(t)) else text_fmt(float(t))
        if label:
            ax.text(b, a, label, ha="center", va="center", fontsize=FS_MIN, color=tc, zorder=4)
    ax.set_xticks(range(len(col_vals))); ax.set_xticklabels([fmt(c) for c in col_vals])
    ax.set_yticks(range(len(row_vals))); ax.set_yticklabels([fmt(r) for r in row_vals])
    ax.set_xlim(-0.5, len(col_vals) - 0.5); ax.set_ylim(-0.5, len(row_vals) - 0.5)
    ax.grid(False)
    ax._mup_no_const_check = True
    return im


# ---------------------------------------------------------------------------
# δ₀ as a trace
# ---------------------------------------------------------------------------


#: δ₀ traces, a diverging palette: the sign of the imbalance is the hue (blue: δ₀ < 0, input norms larger;
#: red: δ₀ > 0, output norms larger; neutral grey at the balanced δ₀ = 0) and the distance from 0 is the
#: lightness (darker = farther), evenly spaced in OKLab lightness from L 0.67 (≥ 3:1 on white) to 0.34 on
#: each side, keyed by how many values that side holds.  Checked with the palette validator of the dataviz
#: skill on white, every pair in a panel compared: every split with up to three values per side clears the
#: colour-blind target (ΔE ≥ 9.4 under protan, deutan and tritan simulation) and the normal-vision floor
#: (ΔE ≥ 15.3).  More than three on one side cannot all be told apart by lightness, so the sign also sets
#: the marker (▼ below 0, ● at 0, ▲ above) and the legend names every value.
DELTA0_NEG = {1: ("#1b63b8",), 2: ("#5196ef", "#003671"), 3: ("#5196ef", "#1b63b8", "#003671"),
              4: ("#5196ef", "#2e74ca", "#0153a6", "#003671")}
DELTA0_POS = {1: ("#b91b25",), 2: ("#f45a56", "#6e020e"), 3: ("#f45a56", "#b91b25", "#6e020e"),
              4: ("#f45a56", "#cc3336", "#a20118", "#6e020e")}
DELTA0_ZERO = "#5d5d5d"
DELTA0_MARKER = {-1: "v", 0: "o", 1: "^"}


def delta0_style(d0s) -> dict:
    """``{δ₀: (colour, marker)}`` of a set of δ₀ values: blue below 0, grey at 0, red above, the lightest step
    nearest 0 on each side (``DELTA0_NEG``, ``DELTA0_ZERO``, ``DELTA0_POS``); keys are floats."""
    vals = sorted({float(d) for d in d0s})
    out = {}
    for side, table, sign in (([d for d in vals if d < 0][::-1], DELTA0_NEG, -1), ([d for d in vals if d > 0], DELTA0_POS, 1)):
        n = len(side)
        if not n:
            continue
        if n in table:
            cols = table[n]
        else:                                     # > 4 on one side: interpolate the four steps (sign marker + legend carry it)
            cm = LinearSegmentedColormap.from_list("delta0", table[4])
            cols = [matplotlib.colors.to_hex(cm(j / (n - 1))) for j in range(n)]
        out.update({d: (c, DELTA0_MARKER[sign]) for d, c in zip(side, cols)})
    if 0.0 in vals:
        out[0.0] = (DELTA0_ZERO, DELTA0_MARKER[0])
    return out


def delta0_handles(d0s) -> list:
    """Legend handles for δ₀ traces in the colours and markers of ``delta0_style``, smallest δ₀ first."""
    st = delta0_style(d0s)
    return [Line2D([], [], color=st[d][0], marker=st[d][1], ms=4, lw=LW_TRACE, label=f"δ₀ = {fmt(d)}") for d in sorted(st)]


def ref_curve(ax, x, y) -> None:
    """A grey reference curve (e.g. e^{−m/N}) drawn below the data, outside the autoscale."""
    ax.plot(np.asarray(x, float), np.asarray(y, float), color=GREY_REF, lw=LW_REF, zorder=1, scalex=False, scaley=False)
