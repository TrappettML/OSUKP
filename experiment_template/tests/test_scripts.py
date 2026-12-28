"""Every script end to end on a tiny grid, in-process, on both backends."""
import os
import warnings

import numpy as np
import pytest

TINY = ["--m", "5", "--s", "2", "--tasks", "9", "--seeds", "3"]


def run(mod_name, argv):
    mod = __import__(mod_name)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)                 # plotting warnings are failures
        return mod.main(argv)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_run_coverage(tmp_path, backend):
    assert run("run_coverage", TINY + ["--backend", backend, "--out", str(tmp_path)]) == 0
    name = "m5_s2_T9"
    assert (tmp_path / "cells" / f"{name}.npz").exists()
    txt = (tmp_path / f"coverage_{name}_errors.txt").read_text()
    assert "eq. cover" in txt and "elements covered after 9 items" in txt
    assert (tmp_path / f"coverage_{name}_errors_rel.png").exists()
    assert f"coverage_{name}.png" in os.listdir(tmp_path / "figures")


def test_backends_write_the_same_cell(tmp_path):
    import common as C
    for be in ("numpy", "jax"):
        run("run_coverage", TINY + ["--backend", be, "--no-figures", "--out", str(tmp_path / be)])
    a = C.load_cell(str(tmp_path / "numpy" / "cells" / "m5_s2_T9.npz"))
    b = C.load_cell(str(tmp_path / "jax" / "cells" / "m5_s2_T9.npz"))
    assert [r["seed"] for r in a["runs"]] == [0, 1, 2] and b["backend"] == "jax"
    np.testing.assert_allclose(a["task"]["covered"], b["task"]["covered"], atol=1e-12, rtol=0)
    assert not (tmp_path / "numpy" / "figures").exists()


def test_cpu_workers_give_the_in_process_result(tmp_path):
    import common as C
    run("run_coverage", TINY + ["--no-figures", "--out", str(tmp_path / "one")])
    run("run_coverage", TINY + ["--no-figures", "--workers", "2", "--out", str(tmp_path / "two")])
    a = C.load_cell(str(tmp_path / "one" / "cells" / "m5_s2_T9.npz"))
    b = C.load_cell(str(tmp_path / "two" / "cells" / "m5_s2_T9.npz"))
    np.testing.assert_array_equal(a["task"]["covered"], b["task"]["covered"])


def test_bad_grid_is_a_clean_exit(tmp_path):
    with pytest.raises(SystemExit):
        run("run_coverage", ["--m", "3", "--s", "5", "--out", str(tmp_path)])
