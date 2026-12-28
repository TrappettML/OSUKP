"""The GPU path on a GPU node: skipped wherever JAX sees no GPU.

    python -m pytest tests/test_gpu.py -v
"""
from dataclasses import asdict

import numpy as np
import pytest

import jax

import union_cover as CV

GPUS = [d for d in jax.devices() if d.platform in ("gpu", "cuda", "rocm")]
pytestmark = pytest.mark.skipif(not GPUS, reason="no GPU visible to JAX")


def _runs(seeds=3, **kw):
    base = dict(m=7, s=3, T=30)
    base.update(kw)
    return [CV.Run(seed=k, **base) for k in range(seeds)]


def test_float64_on_the_gpu():
    import jax_kernel as JK
    JK._jax()
    x = jax.device_put(np.ones(3), GPUS[0])
    assert x.dtype == np.float64 and x.devices() == {GPUS[0]}


def test_batch_on_the_gpu_equals_numpy():
    """The vmapped kernel on the default (GPU) device gives the NumPy reference."""
    import jax_kernel as JK
    runs = _runs()
    J = JK.simulate_batch(runs, chunk=7)
    N_ = CV.stack([CV.simulate(r) for r in runs])
    for k in CV.TASK_KEYS:
        np.testing.assert_allclose(J["task"][k], N_["task"][k], atol=1e-10, rtol=0, err_msg=k)


@pytest.fixture
def small_share(monkeypatch):
    """Workers preallocate 20 % of a card, leaving room beside this process."""
    from sscl_core import gpu
    monkeypatch.setattr(gpu, "GPU_MEM_SHARE", 0.2)


def test_pool_on_gpus_matches_in_process(small_share):
    """``pool.run_jobs`` with ``gpus``: the jobs on the cards give this process's (NumPy) result."""
    from sscl_core import gpu, pool
    gpus = gpu.visible_gpus() or list(range(len(GPUS)))
    jobs = [((i,), {"runs": [asdict(r) for r in _runs(m=m)], "backend": "jax"}, 1.0) for i, m in enumerate((6, 7, 8))]
    res = pool.run_jobs("union_cover:run_job", jobs, gpus=gpus, per_gpu=1)
    for (_, kw, _), r in zip(jobs, res):
        ref = CV.run_job(kw["runs"], backend="numpy")
        for k in CV.TASK_KEYS:
            np.testing.assert_allclose(r["task"][k], ref["task"][k], atol=1e-10, rtol=0)
