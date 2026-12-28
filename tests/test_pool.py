"""``sscl_core.pool``: in-process against worker processes, failure reporting, assignment, the planner."""
import argparse
import os
import pickle

import pytest

from sscl_core import gpu, pool

JOBS = [((i,), {"x": i}, float(i + 1)) for i in range(5)]


def test_in_process_keeps_job_order_and_logs_progress():
    lines = []
    res = pool.run_jobs("jobs_for_tests:square", JOBS, log=lines.append)
    assert [r["y"] for r in res] == [0, 1, 4, 9, 16]
    assert {r["pid"] for r in res} == {os.getpid()}
    assert any("100%" in l for l in lines) and any("job 5/5" in l for l in lines)


def test_cpu_workers_match_in_process():
    lines = []
    res = pool.run_jobs("jobs_for_tests:square", JOBS, workers=2, chunk=8, log=lines.append)
    assert [r["y"] for r in res] == [0, 1, 4, 9, 16]
    assert os.getpid() not in {r["pid"] for r in res} and len({r["pid"] for r in res}) <= 2
    assert {r["chunk"] for r in res} == {"8"} and {r["threads"] for r in res} == {"1"}     # worker_env reached the workers
    assert any("largest first" in l for l in lines)


def test_a_failing_job_raises_with_its_traceback():
    with pytest.raises(RuntimeError, match="job two fails on purpose"):
        pool.run_jobs("jobs_for_tests:boom", [((i,), {"x": i}, 1.0) for i in range(4)], workers=2)
    with pytest.raises(ValueError):
        pool.run_jobs("jobs_for_tests:boom", [((2,), {"x": 2}, 1.0)])                          # in-process: the error itself


def test_no_jobs():
    assert pool.run_jobs("jobs_for_tests:square", []) == []


def test_assign_balances_largest_first():
    unit_of = pool.assign([8, 7, 6, 5, 4], 2)
    load = [sum(c for c, u in zip([8, 7, 6, 5, 4], unit_of) if u == k) for k in range(2)]
    assert unit_of[0] == 0 and unit_of[1] == 1 and abs(load[0] - load[1]) <= 8
    assert pool.assign([1.0], 4) == [0] and pool.n_slots([0, 1], 3) == 6 and pool.n_slots(None, workers=0) == 1


def test_worker_env():
    e = gpu.worker_env(5, [2, 3], 2, 1, chunk=16)
    assert e["CUDA_VISIBLE_DEVICES"] == "3" and e["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.450" and e["MUP_CHUNK"] == "16"
    c = gpu.worker_env(0, None, 1, 1)
    assert c["JAX_PLATFORMS"] == "cpu" and c["OMP_NUM_THREADS"] == "1" and "MUP_CHUNK" not in c or os.environ.get("MUP_CHUNK")


def _args(argv):
    ap = argparse.ArgumentParser()
    pool.add_args(ap)
    return ap.parse_args(argv)


def test_plan_on_the_cpu():
    groups = [(list(range(8)), 100)]
    p = pool.plan(_args(["--workers", "4"]), groups)
    assert p.gpus is None and p.workers == 4 and p.pieces == [4] and p.chunk == 1 and "4 CPU process" in p.describe()
    assert pool.plan(_args([]), groups).describe() == "in-process"


def test_plan_on_mocked_gpus(monkeypatch):
    monkeypatch.setattr(gpu, "visible_gpus", lambda: [0, 1, 2, 3])
    monkeypatch.setattr(gpu, "gpu_memory_gb", lambda: 32.0)
    groups = [(list(range(20)), 400), (list(range(20)), 400)]
    p = pool.plan(_args(["--gpus"]), groups, state_bytes=lambda r, T: 8.0 * 200 * 800)
    assert p.gpus == [0, 1, 2, 3] and p.per_gpu == pool.MAX_PER_GPU and p.pieces == [2, 2] and p.chunk in pool.CHUNKS
    assert p.place == {"gpus": [0, 1, 2, 3], "per_gpu": 3, "workers": 0, "chunk": p.chunk}
    one = pool.plan(_args(["--gpus", "1", "--per-gpu", "1", "--chunk", "16"]), groups[:1])
    assert one.gpus == [1] and one.per_gpu == 1 and one.chunk == 16 and one.pieces == [1]
    with pytest.raises(SystemExit, match="more than a process"):
        pool.plan(_args(["--gpus"]), groups, state_bytes=lambda r, T: 40e9)


def test_in_process_chunk_does_not_leak(monkeypatch):
    """``chunk`` reaches the jobs of its own call only, also when a job raises."""
    monkeypatch.delenv("MUP_CHUNK", raising=False)
    assert pool.run_jobs("jobs_for_tests:square", JOBS[:1], chunk=7)[0]["chunk"] == "7"
    assert "MUP_CHUNK" not in os.environ
    monkeypatch.setenv("MUP_CHUNK", "3")
    with pytest.raises(ValueError):
        pool.run_jobs("jobs_for_tests:boom", [((2,), {"x": 2}, 1.0)], chunk=7)
    assert os.environ["MUP_CHUNK"] == "3" and pool._REPORT is None


def test_in_process_runs_in_the_order_given():
    lines = []
    pool.run_jobs("jobs_for_tests:square", [("small", {"x": 1}, 1.0), ("big", {"x": 2}, 9.0)], log=lines.append)
    done = [l for l in lines if " done in " in l]
    assert "small" in done[0] and "big" in done[1] and not any("largest first" in l for l in lines)


def test_more_workers_than_jobs(tmp_path):
    """The spool keeps the number of units, so a slot without jobs is not taken for another unit's slot."""
    res = pool.run_jobs("jobs_for_tests:square", JOBS[:2], workers=3, keep_dir=str(tmp_path / "spool"))
    assert [r["y"] for r in res] == [0, 1]
    with open(tmp_path / "spool" / "spec.pkl", "rb") as fh:
        spec = pickle.load(fh)
    assert spec["units"] == 3 and max(spec["unit_of"]) == 1


def _spool(tmp_path, func, xs, unit_of, units):
    order = list(range(len(xs)))
    with open(tmp_path / "spec.pkl", "wb") as fh:
        pickle.dump({"func": func, "order": order, "keys": [str(x) for x in xs], "unit_of": unit_of, "units": units}, fh)
    for i, x in enumerate(xs):
        with open(tmp_path / f"job_{i}.pkl", "wb") as fh:
            pickle.dump({"x": x}, fh)


def test_worker_runs_its_unit_first_then_the_others(tmp_path, monkeypatch, capsys):
    """Slot 4 of two cards serves card 0: its jobs first, then card 1's unclaimed ones."""
    _spool(tmp_path, "jobs_for_tests:square", [10, 11, 12, 13], [1, 0, 1, 0], units=2)
    (tmp_path / "claim_2").touch()                                      # another worker has job 2
    monkeypatch.setenv("MUP_POOL_SLOT", "4")
    assert pool._worker(str(tmp_path)) == 0
    done = [l.split(":")[0] for l in capsys.readouterr().out.splitlines() if "done on" in l]
    assert done == ["11", "13", "10"] and not (tmp_path / "res_2.pkl").exists()


def test_worker_reports_a_failure_and_goes_on(tmp_path):
    _spool(tmp_path, "jobs_for_tests:boom", [2, 3], [0, 0], units=1)
    assert pool._worker(str(tmp_path)) == 0
    assert "job two fails on purpose" in (tmp_path / "err_0.txt").read_text()
    with open(tmp_path / "res_1.pkl", "rb") as fh:
        assert pickle.load(fh) == 3


def test_a_dead_worker_is_an_error():
    with pytest.raises(RuntimeError, match="has no result") as e:
        pool.run_jobs("jobs_for_tests:die", [((i,), {"x": i}, 1.0) for i in range(2)], workers=2)
    assert "exited 3" in str(e.value)


def test_plan_splits_for_memory_in_multiples_of_the_cards(monkeypatch):
    monkeypatch.setattr(gpu, "visible_gpus", lambda: [0, 1])
    monkeypatch.setattr(gpu, "gpu_memory_gb", lambda: 10.0)
    args = _args(["--gpus", "--per-gpu", "1"])                          # 9 GB per process
    one_gb = lambda r, T: 2 ** 30 / pool.MEM_FACTOR
    groups = [(list(range(20)), 100)]
    p = pool.plan(args, groups, state_bytes=one_gb)                     # 20 GB: three pieces, rounded up to four
    assert p.pieces == [4] and "split into 4 piece(s)" in p.describe() and p.slots == 2
    with pytest.raises(SystemExit, match="use a smaller batch"):
        pool.plan(args, groups, state_bytes=one_gb, split=False)
    assert pool.plan(args, [(list(range(5)), 100)], state_bytes=one_gb, split=False).pieces == [1]


def test_plan_uses_the_cost_and_falls_back_to_the_node(monkeypatch):
    monkeypatch.setattr(gpu, "visible_gpus", lambda: [])
    monkeypatch.setattr(gpu, "gpu_memory_gb", lambda: 0.0)
    groups = [(list(range(8)), 100), (list(range(8)), 100)]
    p = pool.plan(_args(["--gpus", "auto"]), groups, cost=lambda runs, T: 1.0)
    assert p.gpus == list(range(pool.GPU_COUNT)) and p.mem_gb == pool.GPU_MEM_GB and p.pieces == [2, 2]
    skew = iter([3.0, 1.0])
    assert pool.plan(_args(["--gpus"]), groups, cost=lambda runs, T: next(skew)).pieces == [3, 1]
