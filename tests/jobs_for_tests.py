"""Job functions for ``test_pool.py`` (importable in the pool's worker processes)."""
import os

from sscl_core import pool


def square(x, n=4):
    prog = pool.Progress(n, "task")
    for _ in range(n):
        prog.add(1)
    return {"x": x, "y": x * x, "pid": os.getpid(), "chunk": os.environ.get("MUP_CHUNK"),
            "threads": os.environ.get("OMP_NUM_THREADS"), "where": os.environ.get("MUP_POOL_WHERE")}


def boom(x):
    if x == 2:
        raise ValueError("job two fails on purpose")
    return x


def die(x):
    """The worker process itself ends, without a result or a traceback."""
    os._exit(3)
