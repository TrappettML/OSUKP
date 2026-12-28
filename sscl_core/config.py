"""Load an experiment's defaults from a Python file (``configs/defaults.py``): one dict named ``CONFIG``.

The file is run afresh on every call, so a caller may change the dict it gets.  It is ordinary Python: only load
configs you trust.  Nothing here imports JAX.
"""
from __future__ import annotations

import runpy


def load_config(path: str) -> dict:
    """
    The ``CONFIG`` dict of the Python file ``path``.

    Raises
    ------
    ValueError
        The file is not a ``.py`` file or defines no dict ``CONFIG``.
    """
    if not str(path).endswith(".py"):
        raise ValueError(f"{path}: a config is a .py file with a dict CONFIG")
    cfg = runpy.run_path(str(path)).get("CONFIG")
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} defines no dict CONFIG")
    return cfg
