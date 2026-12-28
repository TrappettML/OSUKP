# Template experiment: elements covered by random items

A stream of `T` items, each `s` distinct elements out of `m` drawn uniformly.  After `t` items the union holds on
average `m (1 − (1 − s/m)^t)` elements (eq. cover).  The experiment compares the simulated union with that equation;
its purpose is to show the layout of `../CONVENTIONS.md` in running code.

## Files

| path | what |
|---|---|
| `union_cover.py` | NumPy reference: `Run`, `make_setup` (all random draws), `simulate`, `theory_covered`, `run_job` |
| `jax_kernel.py` | The same computation in JAX, batched over the seeds of a cell |
| `scripts/run_coverage.py` | The one script: simulation against eq. cover |
| `scripts/common.py`, `scripts/_path.py` | Flags, placement, cell files; the import paths |
| `configs/defaults.py` | The defaults, a dict `CONFIG`; command-line flags override them |
| `run_all.sh` | Every step with every parameter written out |
| `tests/` | `pytest tests` from this folder |

## Running

```bash
python scripts/run_coverage.py                  # the config's grid, in-process, NumPy
python scripts/run_coverage.py --workers 4      # CPU processes
python scripts/run_coverage.py --gpus           # every card of the GPU node, JAX
./run_all.sh --dry-run                          # the commands of the full run
```

| flag | meaning | default |
|---|---|---|
| `--m`, `--s` | elements, elements per item (lists make a grid) | 8, 3 |
| `--tasks`, `--seeds` | items per run, seeds per cell | 40, 10 (`run_all.sh`: 40, 20) |
| `--backend` | `numpy`, `jax`, or `auto` (jax with `--gpus`) | `auto` |
| `--out`, `--no-figures` | output folder; skip the figures | `results/coverage` |
| `--gpus`, `--per-gpu`, `--workers`, `--chunk`, `--split` | placement (`sscl_core.pool`) | in-process |

## What it writes

Under `--out`, per cell `m<m>_s<s>_T<T>`: `cells/<cell>.npz` (raw records), `coverage_<cell>_errors.txt` and its strip
figures, and `figures/coverage_<cell>.png` with the plotted arrays beside it (`.npz`).

## Starting an experiment from it

1. Copy this folder to `../experiments/<name>/`.  The paths need no edit at any depth.
2. Rename and replace `union_cover.py`, including the prefix in `Run.rng_seed`, which keeps the draws of two
   experiments apart.  Do not give a module the name of an installed package (`tests/test_layout.py` checks).
3. Update the module name in `jax_kernel.py`, `scripts/common.py` (also the string `"union_cover:run_job"`) and
   `tests/`, and the pinned seed in `tests/test_jobs.py`.
4. Rewrite the script, config, `run_all.sh` and this README.
