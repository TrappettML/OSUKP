"""``sscl_core.errors``: what a row of the error table holds, its edge cases, and the figure helpers."""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sscl_core import errors as E


def test_theory_is_one_value_or_one_per_seed():
    err = E.Errors()
    err.add("eq. a", "per seed", [1.0, 3.0], [1.5, 3.5])
    np.testing.assert_allclose(err.rows[0][2:4] + err.rows[0][5:], [2.0, 2.5, 0.5, 0.25])
    with pytest.raises(ValueError, match="3 theory values for 2 simulated"):
        err.add("eq. a", "wrong length", [1.0, 2.0, 3.0], [1.0, 1.0])
    assert len(err.rows) == len(err.vals) == 1                         # the refused row left nothing behind


def test_nan_is_the_infeasible_marker():
    err = E.Errors()
    err.add("eq. a", "one infeasible seed", 2.0, [1.0, np.nan, 3.0])
    err.add("eq. a", "no feasible seed", 2.0, [np.nan, np.nan])
    assert err.rows[0][3] == 2.0 and err.rows[0][4] == pytest.approx(np.sqrt(2) / np.sqrt(2))   # s.e. over two seeds
    assert np.isnan(err.rows[1][3]) and np.isnan(err.rows[1][5])
    assert "no feasible seed" in err.text()


def test_rows_without_a_finite_error_are_not_drawn(tmp_path):
    err = E.Errors()
    err.add("eq. a", "no feasible seed", 2.0, [np.nan, np.nan])
    assert err.save(str(tmp_path / "t"), log=lambda s: None) == [str(tmp_path / "t.txt")]


def test_strip_figure_saves_per_seed_errors(tmp_path):
    err = E.Errors("m = 8")
    err.add("eq. a", "relative, %", 2.0, [1.0, 3.0, 2.0])
    err.save(str(tmp_path / "t"), log=lambda s: None)
    with np.load(tmp_path / "t_rel.npz") as z:
        np.testing.assert_allclose(z["row0"], [-50.0, 50.0, 0.0])


def test_finish_lets_the_legibility_warnings_through(tmp_path):
    fig, ax = E.new_fig()
    ax.plot(range(5), np.arange(5.0))
    ax.text(0, 0, "tiny", fontsize=4)
    with pytest.warns(UserWarning, match="text smaller than"):
        E.finish(fig, str(tmp_path / "f"), "m = 8")


def test_band_draws_no_band_without_an_error():
    fig, ax = E.new_fig()
    x = np.arange(3.0)
    E.band(ax, x, x, np.zeros(3))
    assert len(ax.lines) == 1 and len(ax.collections) == 0
    E.band(ax, x, x, np.ones(3))
    assert len(ax.collections) == 1
    plt.close(fig)


def test_write_text_and_fig_dir(tmp_path):
    lines = []
    path = E.write_text(str(tmp_path / "new" / "a.txt"), ["δ₀ = 0", "b"], log=lines.append)
    with open(path) as fh:
        assert fh.read() == "δ₀ = 0\nb\n"
    assert lines == ["δ₀ = 0\nb"]
    assert E.fig_dir(str(tmp_path)) == str(tmp_path / "figures") and (tmp_path / "figures").is_dir()


def test_glyphs_render():
    """Every replacement is valid mathtext in the figure font."""
    fig = plt.figure()
    fig.text(0, 0.5, E.glyphs(" ".join(a for a, _ in E.GLYPHS)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig.canvas.draw()
    plt.close(fig)
