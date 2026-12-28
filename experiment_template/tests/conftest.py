import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import _path  # noqa: E402,F401  (the experiment and the repo on sys.path)

# On a GPU node the test process must not grab 75 % of every card: the GPU tests
# start one subprocess per card beside it.  Must precede the first ``import jax``.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
