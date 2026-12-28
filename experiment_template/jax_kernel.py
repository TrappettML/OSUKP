"""The GPU path of the template: ``union_cover.simulate`` in JAX, batched over the seeds of a cell.

The same draws (made on the host by ``union_cover.make_setup``, so every backend reads the same numbers) and the same
records (``union_cover.TASK_KEYS``); ``tests/test_kernel.py`` holds them equal to the NumPy reference.

Device (JAX, float64): one ``lax.scan`` over a chunk of tasks, ``vmap``'d over the seeds.  The kernel is compiled
once per static shape (``lru_cache``); ``chunks`` uses one fixed chunk size with one smaller remainder, so a stream
compiles at most twice.  The state is donated on a GPU: keep the returned state and never touch the old one.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

import union_cover as CV

DEFAULT_CHUNK = 50            # tasks per device call; ``MUP_CHUNK`` or ``--chunk`` overrides


def _jax():
    import sscl_core._x64  # noqa: F401  (x64 before any array)
    import jax
    import jax.numpy as jnp
    return jax, jnp


def chunk_size(chunk: Optional[int] = None) -> int:
    import os
    if chunk:
        return int(chunk)
    env = os.environ.get("MUP_CHUNK")
    return max(1, int(env)) if env else DEFAULT_CHUNK


def chunks(T: int, size: int) -> list:
    """[(start, n)]: full chunks of ``size`` and one smaller remainder."""
    return [(a, min(size, T - a)) for a in range(0, T, size)]


@lru_cache(maxsize=16)
def _scan(m: int, s: int, n_tasks: int):
    """The compiled, seed-``vmap``'d scan over ``n_tasks`` tasks: (held (B, m), items (B, n, s)) → (held, covered (B, n))."""
    jax, jnp = _jax()

    def task(held, item):
        held = held.at[item].set(1.0)
        return held, jnp.sum(held)

    def run(held, items):
        return jax.lax.scan(task, held, items)

    donate = (0,) if jax.default_backend() != "cpu" else ()
    return jax.jit(jax.vmap(run), donate_argnums=donate)


def simulate_batch(runs: Sequence[CV.Run], chunk: Optional[int] = None, progress=None) -> dict:
    """The runs of one cell as one batch; NumPy arrays out, leading seed axis (the shape of ``union_cover.stack``)."""
    jax, jnp = _jax()
    r0 = runs[0]
    assert all(r.cell() == r0.cell() for r in runs), "a job is homogeneous: one cell"
    items = np.stack([CV.make_setup(r)["items"] for r in runs])          # (B, T, s), host draws
    held = jnp.zeros((len(runs), r0.m), dtype=jnp.float64)
    out = []
    for a, n in chunks(r0.T, chunk_size(chunk)):
        held, cov = _scan(r0.m, r0.s, n)(held, jnp.asarray(items[:, a:a + n]))
        out.append(np.asarray(cov))                                      # one host sync per chunk
        if progress:
            progress(n)
    return {"task": {"covered": np.concatenate(out, axis=1)}}
