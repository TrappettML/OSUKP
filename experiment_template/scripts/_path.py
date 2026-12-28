"""Make ``sscl_core`` and this experiment's modules importable when a script is run from anywhere.

``ROOT`` is this experiment's folder (its ``configs/``, ``results/`` and model modules); ``REPO`` is the nearest folder
above it that holds ``sscl_core/``, so this file is identical in every experiment at any depth
(``experiment_template/``, ``experiments/<name>/``).  Import it first in every script; ``tests/conftest.py`` does too.
"""
import os
import sys


def find_repo(start: str) -> str:
    """The nearest folder at or above ``start`` that holds ``sscl_core/``."""
    d = os.path.abspath(start)
    while not os.path.isfile(os.path.join(d, "sscl_core", "__init__.py")):
        up = os.path.dirname(d)
        if up == d:
            raise ImportError(f"no folder above {start} holds sscl_core/")
        d = up
    return d


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = find_repo(ROOT)
for _p in (os.path.join(ROOT, "scripts"), ROOT, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)
