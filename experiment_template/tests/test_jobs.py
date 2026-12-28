"""Runs → jobs → placement → merged cells, and the cell files (``union_cover``, ``scripts/common.py``)."""
import argparse
from dataclasses import asdict

import numpy as np
import pytest

import common as C
import union_cover as CV


def _args(argv):
    ap = argparse.ArgumentParser()
    C.add_args(ap, "coverage")
    return ap.parse_args(argv)


def test_make_runs_grid_order_and_bounds():
    runs = CV.make_runs({"m": [5, 6], "s": 2, "tasks": 4}, range(2))
    assert [(r.m, r.seed) for r in runs] == [(5, 0), (5, 1), (6, 0), (6, 1)] and {r.T for r in runs} == {4}
    for s in (0, 6):
        with pytest.raises(ValueError):
            CV.make_runs({"m": 5, "s": s}, [0])


def test_draws_are_pinned():
    """Every stored result depends on the seed hash: a change of it (or of the draw order) must be deliberate."""
    assert CV.Run(seed=0).rng_seed() == 5766894058648887918
    items = CV.make_setup(CV.Run(seed=0, m=8, s=3, T=50))["items"]
    assert items.shape == (50, 3) and all(len(set(i)) == 3 for i in items) and items.min() >= 0 and items.max() < 8


@pytest.mark.parametrize("split", [1, 2, 3, 99])
def test_jobs_are_homogeneous_and_lose_no_run(split):
    runs = CV.make_runs({"m": [5, 6], "s": 2}, range(5))
    jobs = CV.jobs_of(runs, split)
    assert all(len({r.cell() for r in j}) == 1 for j in jobs)
    assert [r for j in jobs for r in j] == runs and len(jobs) == 2 * min(split, 5)


def test_merge_restores_the_seed_order():
    parts = [CV.run_job([asdict(CV.Run(seed=k, T=6)) for k in ks]) for ks in ([3, 1], [0, 2])]
    res = C.merge(parts)
    ref = CV.stack([CV.simulate(CV.Run(seed=k, T=6)) for k in range(4)])
    assert [r["seed"] for r in res["runs"]] == [0, 1, 2, 3]
    np.testing.assert_array_equal(res["task"]["covered"], ref["task"]["covered"])


def test_cell_file_round_trip(tmp_path):
    res = CV.run_job([asdict(CV.Run(seed=k, T=6)) for k in range(2)])
    path = C.save_cell(str(tmp_path / "cells" / "a.npz"), res)
    back = C.load_cell(path)
    assert back["runs"] == res["runs"] and back["backend"] == "numpy" and C.cell_files(str(tmp_path)) == [path]
    np.testing.assert_array_equal(back["task"]["covered"], res["task"]["covered"])


def test_flags_override_the_config():
    base = C.load_grid(_args([]))
    assert set(base) == set(C.GRID_KEYS)
    assert C.load_grid(_args(["--m", "4", "--seeds", "2"])) == {**base, "m": [4], "seeds": 2}


def test_backend_and_placement(monkeypatch):
    from sscl_core import gpu, pool
    monkeypatch.setattr(gpu, "visible_gpus", lambda: [0, 1])
    assert C.backend(_args([])) == "numpy" and C.backend(_args(["--gpus"])) == "jax"
    assert C.backend(_args(["--gpus", "--backend", "numpy"])) == "numpy"
    assert C.placement(_args(["--workers", "3"]), 5) == {"gpus": None, "workers": 3, "chunk": None}
    assert C.placement(_args(["--gpus"]), 1)["per_gpu"] == 1
    many = C.placement(_args(["--gpus"]), 100)
    assert many["gpus"] == [0, 1] and many["per_gpu"] == pool.MAX_PER_GPU
    assert C.placement(_args(["--gpus", "3", "--per-gpu", "2"]), 100) == {"gpus": [3], "per_gpu": 2, "chunk": None}


def test_chunks_cover_the_stream(monkeypatch):
    import jax_kernel as JK
    assert JK.chunks(23, 10) == [(0, 10), (10, 10), (20, 3)]
    monkeypatch.setenv("MUP_CHUNK", "9")
    assert JK.chunk_size() == 9 and JK.chunk_size(4) == 4
    monkeypatch.delenv("MUP_CHUNK")
    assert JK.chunk_size() == JK.DEFAULT_CHUNK
