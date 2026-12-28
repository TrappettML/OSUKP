"""Worker environments and GPU queries for the Xeon and the GPU node (cyclops: POWER9, 4× V100 32 GB).

The generic part of ``sscl_core/driver.py`` of the SteadyStateCL code (the sweep launcher was left behind).

CPU (``gpus=None``)
    One thread-pinned process per worker slot (``PINNED_ENV``: XLA and BLAS single-threaded).
GPU (``gpus=[0, 1, 2, 3]``)
    ``per_gpu`` processes per listed GPU; slot ``s`` sees only ``CUDA_VISIBLE_DEVICES=gpus[s % len(gpus)]``,
    so every process holds one batch on one device.  JAX preallocates a fraction of the device memory per
    process, so the fraction is set to share the card between the ``per_gpu`` processes (``GPU_MEM_SHARE``).

Nothing here imports JAX.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import Optional

#: Thread pinning for CPU workers: XLA and BLAS single-threaded.
PINNED_ENV = {
    "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "JAX_PLATFORMS": "cpu",
}

#: Host-side threads of a GPU worker: the Python loop and the NumPy moment
#: sums are tiny, so one thread each keeps ``per_gpu`` processes from fighting.
GPU_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "JAX_PLATFORMS": "cuda,cpu",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "true",
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",          # ids as nvidia-smi lists them
}
#: Share of a GPU's memory the ``per_gpu`` processes may preallocate between them.
GPU_MEM_SHARE = 0.9


def visible_gpus() -> list[int]:
    """
    GPU ids on this host, from ``CUDA_VISIBLE_DEVICES`` or ``nvidia-smi`` (empty when neither says).

    Returns
    -------
    list of int
    """
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [int(x) for x in env.split(",") if x.strip().lstrip("-").isdigit() and int(x) >= 0]
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=30).stdout
            return [int(x) for x in out.split() if x.strip().isdigit()]
        except (subprocess.SubprocessError, ValueError):
            return []
    return []


def gpu_memory_gb() -> float:
    """
    Smallest device memory of the host's GPUs in GB from ``nvidia-smi`` (0.0 when it cannot be asked).

    Returns
    -------
    float
    """
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=30).stdout
            mib = [float(x) for x in out.split() if x.strip().replace(".", "").isdigit()]
            return min(mib) / 1024.0 if mib else 0.0
        except (subprocess.SubprocessError, ValueError):
            return 0.0
    return 0.0


def worker_env(slot: int, gpus: Optional[list[int]], per_gpu: int, threads_per_worker: int,
               chunk: Optional[int] = None) -> dict:
    """
    Environment of the subprocess in worker slot ``slot``.

    Parameters
    ----------
    slot : int
        0 … workers − 1; on a GPU node slot ``s`` uses ``gpus[s % len(gpus)]``.
    gpus : list of int or None
        None: CPU placement (``PINNED_ENV``).
    per_gpu : int
        Processes sharing one GPU (sets the preallocation fraction).
    threads_per_worker : int
        XLA/BLAS threads of a CPU worker (1 recommended).
    chunk : int, optional
        Tasks per device call (``MUP_CHUNK``); None keeps the backend default.

    Returns
    -------
    dict
        A full environment (a copy of ``os.environ`` with the overrides).
    """
    env = dict(os.environ)
    if gpus:
        env.update(GPU_ENV)
        env["CUDA_VISIBLE_DEVICES"] = str(gpus[slot % len(gpus)])
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = f"{GPU_MEM_SHARE / max(per_gpu, 1):.3f}"
    else:
        env.update(PINNED_ENV)
        if threads_per_worker != 1:
            env["XLA_FLAGS"] = f"--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads={threads_per_worker}"
            env["OMP_NUM_THREADS"] = str(threads_per_worker)
    if chunk is not None and chunk > 0:
        env["MUP_CHUNK"] = str(int(chunk))
    return env
