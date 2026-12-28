"""``sscl_core.gpu`` without a GPU: the card queries against a mocked ``nvidia-smi``, and the worker environments."""
import subprocess
from types import SimpleNamespace

import pytest

from sscl_core import gpu


@pytest.fixture
def smi(monkeypatch):
    """``smi(text)`` makes ``nvidia-smi`` answer ``text``; an exception instance is raised instead."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def answer(out):
        def run(*a, **k):
            if isinstance(out, Exception):
                raise out
            return SimpleNamespace(stdout=out)
        monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
        monkeypatch.setattr(gpu.subprocess, "run", run)
    return answer


def test_visible_gpus_from_the_environment(monkeypatch):
    for env, ids in (("0,2", [0, 2]), ("", []), ("-1", []), (" 1 , 3 ", [1, 3])):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", env)
        assert gpu.visible_gpus() == ids


def test_queries_read_nvidia_smi(smi):
    smi("0\n1\n2\n3\n")
    assert gpu.visible_gpus() == [0, 1, 2, 3]
    smi("32768\n16384\n")
    assert gpu.gpu_memory_gb() == 16.0                                 # the smallest card


@pytest.mark.parametrize("out", ["", "No devices were found", subprocess.TimeoutExpired("nvidia-smi", 30)])
def test_queries_when_nvidia_smi_has_no_answer(smi, out):
    smi(out)
    assert gpu.visible_gpus() == [] and gpu.gpu_memory_gb() == 0.0


def test_queries_without_nvidia_smi(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gpu.shutil, "which", lambda name: None)
    assert gpu.visible_gpus() == [] and gpu.gpu_memory_gb() == 0.0


def test_worker_env_slots_cycle_over_the_cards_and_share_their_memory():
    envs = [gpu.worker_env(s, [0, 1], 3, 1) for s in range(6)]
    assert [e["CUDA_VISIBLE_DEVICES"] for e in envs] == ["0", "1"] * 3
    assert 3 * float(envs[0]["XLA_PYTHON_CLIENT_MEM_FRACTION"]) == pytest.approx(gpu.GPU_MEM_SHARE)


def test_worker_env_threads_of_a_cpu_worker():
    e = gpu.worker_env(0, None, 1, 4)
    assert e["OMP_NUM_THREADS"] == "4" and "intra_op_parallelism_threads=4" in e["XLA_FLAGS"]
