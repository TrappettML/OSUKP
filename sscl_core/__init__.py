"""Shared tooling of the SetUnionKnapsack experiments (the model-independent part of the ``sscl_core`` of the SteadyStateCL code; same package name).

``_x64`` (float64 in JAX), ``device`` (backend, chunk), ``gpu`` (worker environments, cards), ``pool`` (jobs over
GPUs / CPU workers / in-process, ``--gpus`` planning), ``plotting`` (the one style file), ``errors`` (the
equation-against-simulation table), ``config`` (an experiment's defaults).  Only ``_x64`` and
``device`` import JAX; an experiment folder holds its own model, kernels, ``scripts/``, ``configs/`` and ``tests/`` (see ``experiment_template/`` and ``CONVENTIONS.md``).
"""
