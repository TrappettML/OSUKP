"""Every script end to end on a tiny grid, in-process, on both backends."""
import csv
import os
import warnings

import numpy as np
import pytest

from sscl_core.config import load_config

TINY = ["--m", "5", "--s", "2", "--n0", "3", "--tasks", "40", "--seeds", "2"]


def run(mod_name, argv):
    mod = __import__(mod_name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mod.main(argv)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_run_stream(tmp_path, backend):
    run("run_stream", TINY + ["--curriculum", "random", "B5", "--backend", backend, "--out", str(tmp_path)])
    for cur in ("random", "chain"):
        name = f"{cur}_m5_s2_n3_d0_lam4"
        assert (tmp_path / "cells" / f"{name}.npz").exists()
        assert (tmp_path / f"checks_{name}_errors.txt").exists()
        assert (tmp_path / f"checks_{name}_measured.txt").exists()
        figs = set(os.listdir(tmp_path / "figures"))
        for stem in (f"pool_error_{name}.png", f"settling_tasks_{name}.png", f"settling_with_e_{name}.png",
                     f"settling_combos_{name}.png", f"Y_{name}_task1.png", f"Y_{name}_task20.png", f"scatter_I_{name}.png",
                     f"scatter_A_{name}.png", f"arrival_{name}.png", f"units_{name}.png"):
            assert stem in figs, stem
        assert f"Y_{name}_task50.png" not in figs                                     # beyond the 40 tasks
        with open(tmp_path / "tables" / f"settling_{name}.csv") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 2 * 5 * 3                                                 # seeds × pools × ε
    assert (tmp_path / "figures" / "curricula_m5_s2_n3_d0_lam4.png").exists()
    assert (tmp_path / "tables" / "curricula_m5_s2_n3_d0_lam4.csv").exists()


def test_backends_write_the_same_cell(tmp_path):
    import common as C
    for be in ("numpy", "jax"):
        run("run_stream", TINY + ["--backend", be, "--no-figures", "--out", str(tmp_path / be)])
    a = C.load_cell(str(tmp_path / "numpy" / "cells" / "random_m5_s2_n3_d0_lam4.npz"))
    b = C.load_cell(str(tmp_path / "jax" / "cells" / "random_m5_s2_n3_d0_lam4.npz"))
    assert [r["seed"] for r in a["runs"]] == [0, 1]
    for k in a["state"]:
        np.testing.assert_allclose(a["state"][k], b["state"][k], atol=1e-10, rtol=0)


def test_blocks_needs_s_to_divide_m(tmp_path):
    with pytest.raises(SystemExit):
        run("run_stream", TINY + ["--curriculum", "blocks", "--out", str(tmp_path)])
    run("run_stream", ["--m", "4", "--s", "2", "--n0", "3", "--tasks", "30", "--seeds", "1", "--curriculum", "B2",
                       "--backend", "jax", "--out", str(tmp_path)])
    assert (tmp_path / "cells" / "blocks_m4_s2_n3_d0_lam4.npz").exists()


def test_make_figures_alone(tmp_path):
    run("run_stream", TINY + ["--backend", "jax", "--no-figures", "--out", str(tmp_path)])
    assert not (tmp_path / "figures").exists()
    paths = run("make_figures", ["--dir", str(tmp_path)])
    assert any(p.endswith("pool_error_random_m5_s2_n3_d0_lam4.png") for p in paths)


def test_run_scaling(tmp_path):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = load_config(os.path.join(here, "configs", "defaults.py"))
    cfg["scaling"] = {"ms": [[4, 2], [5, 2]], "n0": [2, 3], "delta0": [0, 1], "lam": [2, 4], "sigma0": [1.0]}
    cfg_path = tmp_path / "tiny.py"
    cfg_path.write_text(f"CONFIG = {cfg!r}\n")
    run("run_scaling", ["--config", str(cfg_path), "--m", "4", "--s", "2", "--n0", "3", "--tasks", "80", "--seeds", "2",
                        "--backend", "jax", "--out", str(tmp_path / "out")])
    out = tmp_path / "out"
    for f in ("scaling.csv", "scaling_errors.txt", "scaling_measured.txt", "figures/efold_ms.png", "figures/settle_ms.png",
              "figures/factor_n0.png", "figures/factor_delta0.png", "figures/factor_lam.png", "figures/factor_sigma0.png"):
        assert (out / f).exists(), f
    with open(out / "scaling.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len({r["cell"] for r in rows}) == 5                                         # default cell once; σ₀ = 1 is it
    assert all(float(r["factor"]) < float(r["bound_factor"]) + 0.02 for r in rows if r["factor"] != "nan")
