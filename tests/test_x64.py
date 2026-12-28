def test_x64_enabled():
    import jax.numpy as jnp
    import sscl_core._x64  # noqa: F401
    from sscl_core import device
    assert jnp.zeros(1).dtype == jnp.float64
    assert "x64=True" in device.describe()


def test_default_chunk(monkeypatch):
    from sscl_core import device
    monkeypatch.delenv("MUP_CHUNK", raising=False)
    assert device.default_chunk(8) == 8
    assert device.default_chunk() == (device.GPU_CHUNK if device.is_gpu() else 1)
    monkeypatch.setenv("MUP_CHUNK", "32")
    assert device.default_chunk() == 32 and device.default_chunk(4) == 4


def test_pool_and_plotting_do_not_import_jax():
    """Argument parsing, plotting and the pool's parent process stay JAX-free."""
    import subprocess
    import sys
    import os
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = "import sys; import sscl_core, sscl_core.pool, sscl_core.gpu, sscl_core.plotting, sscl_core.errors, sscl_core.config; print('jax' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=repo)
    assert out.stdout.strip() == "False", out.stderr
