"""The style file and the error table: figures render, and a legible figure raises no warning."""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sscl_core import errors as E
from sscl_core import plotting as P


def test_figure_saves_without_warnings(tmp_path):
    fig, ax = E.new_fig()
    x = np.arange(1, 20)
    E.band(ax, x, np.sqrt(x), 0.1 * np.ones(len(x)), color=P.COLORS["blue"])
    P.ref_line(ax, 2.0)
    ax.set_xlabel("items seen")
    ax.set_ylabel("elements covered")
    with warnings.catch_warnings():
        warnings.simplefilter("error")                              # plotting warnings are failures
        P.title(fig, "m = 8, s = 3, δ₀ = 0, λ = 4")
        P.caption(fig, "Mean over seeds with its ±1 s.e. band.")
        P.fig_legend(fig, [E.line_handle("simulated", P.COLORS["blue"])], styles=[("--", "equation")])
        out = P.save(fig, str(tmp_path / "fig"), {"x": x})
    assert out.endswith("fig.png") and (tmp_path / "fig.npz").exists()


def test_grid_is_two_dimensional_and_warns_when_too_wide(tmp_path):
    fig, axes = P.grid(2, 3)
    assert axes.shape == (2, 3)
    P.title(fig, "a grid")
    P.save(fig, str(tmp_path / "g"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fig, _ = P.grid(1, P.MAX_COLS + 1)
        assert any("split it" in str(x.message) for x in w)
    plt.close(fig)


def test_fmt_and_delta0_style():
    assert P.fmt(4.0) == "4" and P.fmt(0.5) == "0.5"
    st = P.delta0_style([-1, 0, 1])
    assert len({st[d][0] for d in (-1.0, 0.0, 1.0)}) == 3 and len(P.delta0_handles([-1, 0, 1])) == 3


def test_error_table(tmp_path):
    err = E.Errors("m = 8, s = 3")
    err.add("eq. cover", "elements covered", 5.0, np.array([5.1, 4.9, 5.3]))
    err.add("fact (iii)", "change outside the gate", 0.0, [1e-12, -2e-12])
    err.add("eq. x", "not drawn", 1.0, 1.5, fig=False)
    eq, what, th, sim, se, e, rel = err.rows[0]
    np.testing.assert_allclose([th, sim, e, rel], [5.0, 5.1, 0.1, 0.02])
    np.testing.assert_allclose(se, np.std([5.1, 4.9, 5.3], ddof=1) / np.sqrt(3))
    assert np.isnan(err.rows[1][6])                                 # no relative error where the theory is zero
    paths = err.save(str(tmp_path / "t"), log=lambda s: None)
    assert [p.rsplit("/", 1)[1] for p in paths] == ["t.txt", "t_rel.png", "t_abs.png"]
    assert "+2.0%" in (tmp_path / "t.txt").read_text()


@pytest.fixture
def ax():
    fig, axes = P.grid(1, 1)
    yield axes[0, 0]
    plt.close(fig)


def _saved_warnings(tmp_path, draw, titled=True):
    fig, axes = P.grid(1, 1)
    draw(axes[0, 0])
    if titled:
        P.title(fig, "m = 8")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        P.save(fig, str(tmp_path / "f"))
    return " | ".join(str(x.message) for x in w)


def test_save_checks_name_what_is_illegible(tmp_path):
    line = lambda ax: ax.plot(range(5), range(5), label="a")
    assert _saved_warnings(tmp_path, line) == ""
    assert "without a suptitle" in _saved_warnings(tmp_path, line, titled=False)
    assert "all identical" in _saved_warnings(tmp_path, lambda ax: ax.plot(range(5), [1] * 5))
    assert "legend inside" in _saved_warnings(tmp_path, lambda ax: (line(ax), ax.legend()))
    assert "past the figure edge" in _saved_warnings(tmp_path, lambda ax: (line(ax), ax.text(2, 2, "long " * 40)))
    assert "all identical" not in _saved_warnings(tmp_path, lambda ax: P.na_slot(ax, "not applicable"))


def test_block_mean_respects_cuts_and_nan():
    x = np.arange(6.0)
    Y = np.array([[0, 1, 2, 3, 4, np.nan], [2, 3, 4, 5, 6, np.nan]])
    xb, mean, se = P.block_mean(x, Y, 2, cuts=(3,))                     # blocks [0,1] [2] | [3,4] [5]
    np.testing.assert_allclose(xb, [0.5, 2.0, 3.5, 5.0])
    np.testing.assert_allclose(mean, [1.5, 3.0, 4.5, np.nan])
    np.testing.assert_allclose(se, [np.std([0, 1, 2, 3], ddof=1) / 2, 1.0, np.std([3, 4, 5, 6], ddof=1) / 2, np.nan])


def test_sym_limits(ax):
    assert P.sym_limits([ax], [np.nan, -2.0, 1.0], floor=0.5) == pytest.approx(2.16)
    assert ax.get_ylim() == pytest.approx((-2.16, 2.16))
    assert P.sym_limits([ax], [np.nan], floor=0.5) == 0.5 and P.sym_limits([ax], [9.0], floor=0.5, clip=3.0) == 3.0


def test_axis_helpers(ax):
    ax.plot([4, 8, 16], [1, 10, 100])
    P.discrete_ticks(ax, [16, 4, 8, 4.0])
    P.logaxis(ax, "y")
    ax.figure.canvas.draw()
    assert [t.get_text() for t in ax.get_xticklabels()] == ["4", "8", "16"] and ax.get_yscale() == "log"


def test_heat_map_prints_values_and_hatches_missing(ax):
    im = P.heat_map(ax, [[0.0, 1.0], [np.nan, 0.5]], [[0.0, "max"], [np.nan, 0.512]], [1, 2], [4.0, 8.0],
                    outline=np.eye(2, dtype=bool))
    assert im.get_clim() == (0.0, 1.0) and sorted(t.get_text() for t in ax.texts) == ["0", "0.51", "max"]
    assert sum(p.get_hatch() == "///" for p in ax.patches) == 1 and [t.get_text() for t in ax.get_xticklabels()] == ["4", "8"]


def test_overlay_returns_the_median_and_edge_markers_flag_outliers(ax):
    np.testing.assert_allclose(P.overlay(ax, [0, 1], [[0, 1], [2, 3], [4, np.nan]], "k"), [2.0, 2.0])
    ax.set_ylim(0, 1)
    P.edge_markers(ax, [0, 1, 2], [5.0, 0.5, -7.0])
    assert [t.get_text() for t in ax.texts] == ["5", "-7"] and ax.get_ylim() == (0, 1)


def test_reference_curve_leaves_the_autoscale_alone(ax):
    ax.plot([0, 1], [0, 1])
    before = ax.get_ylim()
    P.ref_curve(ax, [0, 1], [0, 50])
    assert len(ax.lines) == 2 and ax.get_ylim() == before


def test_wrapped_title_caption_and_legend_grow_the_figure_not_the_panels(tmp_path):
    fig, axes = P.grid(1, 1)
    axes[0, 0].plot(range(4), range(4))
    h0 = fig.get_size_inches()[1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        P.title(fig, ", ".join(f"field{i} = {i}" for i in range(12)))
        P.caption(fig, "a caption that is long enough to wrap, " * 4 + "with $a + b$ kept whole")
        P.fig_legend(fig, [E.line_handle(f"condition {i}") for i in range(6)])
        assert fig._mup["title_lines"] > 1 and fig._mup["caption_lines"] > 1 and fig._mup["legend_rows"] > 1
        assert fig.get_size_inches()[1] > h0 and fig._mup["panel_h"] == P.PANEL[1]
        P.save(fig, str(tmp_path / "f"))


def test_delta0_palette_with_many_values_keeps_every_value_distinct():
    st = P.delta0_style(range(-6, 7))
    assert len(st) == 13 and len({c for c, _ in st.values()}) == 13
    assert {m for d, (_, m) in st.items() if d < 0} == {"v"} and st[0.0] == (P.DELTA0_ZERO, "o")


def test_index_and_column_chunks(tmp_path):
    fig, axes = P.grid(1, 1)
    axes[0, 0].plot(range(4), range(4))
    P.title(fig, "m = 8")
    index = []
    P.save(fig, str(tmp_path / "figures" / "f"), index=index, family="cover", cell="m8")
    P.write_index(str(tmp_path / "figures"), index)
    assert "| cover | m8 | `figures/f.png` |" in (tmp_path / "figures" / "INDEX.md").read_text()
    assert P.col_chunks(range(8)) == [[0, 1, 2, 3, 4, 5], [6, 7]] and P.col_chunks([]) == [[]]
