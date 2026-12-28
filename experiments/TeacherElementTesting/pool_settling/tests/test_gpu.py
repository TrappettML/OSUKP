"""The GPU path on a GPU node: skipped wherever JAX sees no GPU.

    python -m pytest tests/test_gpu.py -v
"""
from dataclasses import asdict

import numpy as np
import pytest

import jax

import pool_settling as PS

GPUS = [d for d in jax.devices() if d.platform in ("gpu", "cuda", "rocm")]
pytestmark = pytest.mark.skipif(not GPUS, reason="no GPU visible to JAX")


def _runs(seeds=3, **kw):
    base = dict(curriculum="random", m=6, s=3, n0=5, T=30)
    base.update(kw)
    return [PS.Run(seed=s, **base) for s in range(seeds)]


def test_float64_on_the_gpu():
    import jax_kernel as JK
    JK._jax()
    x = jax.device_put(np.ones(3), GPUS[0])
    assert x.dtype == np.float64 and x.devices() == {GPUS[0]}


def test_batch_on_the_gpu_equals_numpy():
    """The vmapped kernel on the default (GPU) device gives the NumPy reference."""
    import jax_kernel as JK
    runs = _runs(delta0=0.5)
    J = JK.simulate_batch(runs, chunk=7)
    N_ = PS.stack([PS.simulate(r) for r in runs])
    for k in PS.STATE_KEYS:
        np.testing.assert_allclose(J["state"][k], N_["state"][k], atol=1e-8, rtol=0, err_msg=k)


@pytest.fixture
def small_share(monkeypatch):
    """Workers preallocate 20 % of a card, leaving room beside this process (as in muP_experiment/tests/test_gpu.py)."""
    from sscl_core import gpu
    monkeypatch.setattr(gpu, "GPU_MEM_SHARE", 0.2)


def test_pool_on_gpus_matches_in_process(small_share):
    """``pool.run_jobs`` with ``gpus``: the jobs on the cards give this process's (NumPy) result."""
    from sscl_core import gpu, pool
    gpus = gpu.visible_gpus() or list(range(len(GPUS)))
    jobs = [((i,), {"runs": [asdict(r) for r in _runs(curriculum=c)], "backend": "jax"}, 1.0)
            for i, c in enumerate(("random", "tied", "chain"))]
    res = pool.run_jobs("pool_settling:run_job", jobs, gpus=gpus, per_gpu=1)
    for (_, kw, _), r in zip(jobs, res):
        ref = PS.run_job(kw["runs"], backend="numpy")
        for k in PS.STATE_KEYS:
            np.testing.assert_allclose(r["state"][k], ref["state"][k], atol=1e-8, rtol=0)
