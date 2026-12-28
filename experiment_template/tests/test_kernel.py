"""The JAX kernel against the NumPy reference, and the kernel's own invariants."""
from dataclasses import asdict

import numpy as np
import pytest

import union_cover as CV
import jax_kernel as JK


def _runs(seeds=3, **kw):
    base = dict(m=7, s=3, T=23)
    base.update(kw)
    return [CV.Run(seed=k, **base) for k in range(seeds)]


def test_jax_equals_numpy():
    runs = _runs()
    J = JK.simulate_batch(runs)
    N_ = CV.stack([CV.simulate(r) for r in runs])
    for k in CV.TASK_KEYS:
        assert J["task"][k].dtype == np.float64
        np.testing.assert_allclose(J["task"][k], N_["task"][k], atol=1e-12, rtol=0, err_msg=k)


@pytest.mark.parametrize("chunk", [1, 5, 23, 100])
def test_chunk_does_not_change_the_result(chunk):
    runs = _runs()
    a = JK.simulate_batch(runs, chunk=chunk)["task"]["covered"]
    b = JK.simulate_batch(runs, chunk=7)["task"]["covered"]
    np.testing.assert_array_equal(a, b)


def test_seeds_are_independent_and_reproducible():
    a, b = CV.Run(seed=0), CV.Run(seed=1)
    assert not np.array_equal(CV.make_setup(a)["items"], CV.make_setup(b)["items"])
    np.testing.assert_array_equal(CV.make_setup(a)["items"], CV.make_setup(CV.Run(seed=0))["items"])
    assert CV.Run(seed=0, m=9).rng_seed() != a.rng_seed()                 # another cell, another stream


def test_a_batch_is_one_cell():
    with pytest.raises(AssertionError):
        JK.simulate_batch([CV.Run(seed=0, m=7), CV.Run(seed=0, m=8)])


def test_run_job_backends_agree_and_report_progress():
    from sscl_core import pool
    runs = [asdict(r) for r in _runs()]
    lines = []
    pool._REPORT = lines.append
    try:
        a = CV.run_job(runs, backend="numpy")
        b = CV.run_job(runs, backend="jax", chunk=5)
    finally:
        pool._REPORT = None
    np.testing.assert_allclose(a["task"]["covered"], b["task"]["covered"], atol=1e-12, rtol=0)
    assert a["runs"] == runs and any("100%" in l for l in lines)
    with pytest.raises(ValueError):
        CV.run_job(runs, backend="torch")
