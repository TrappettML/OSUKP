# SetUnionKnapsack code

Base for the knapsack experiments: the model-independent tooling of the SteadyStateCL code
(`SteadyStateCL/code/SteadyStateCL`, copied 2026-12-28; the package keeps its name, `sscl_core`, and its
environment variables, `MUP_CHUNK` and `MUP_POOL_*`), a worked template experiment, and the notes for the GPU
node.  Two of its knapsack experiments were copied too, into `experiments/TeacherElementTesting/`; its μP model,
kernels and sweeps stay there.

## Contents

| path | what |
|---|---|
| `sscl_core/` | The shared package (`import sscl_core`). `_x64.py` float64 in JAX; `device.py` backend and chunk default; `gpu.py` worker environments and card queries; `pool.py` jobs over GPUs, CPU workers or in-process, with the `--gpus` flags and planner; `plotting.py` the one style file; `config.py` loads an experiment's `configs/defaults.py`; `errors.py` the equation-against-simulation table and one-axis figure helpers. |
| `tests/` | Tests of `sscl_core` (`pytest tests` from this folder). |
| `experiment_template/` | A complete small experiment in the layout every experiment follows: NumPy reference (`union_cover.py`), JAX kernel batched over seeds (`jax_kernel.py`), `scripts/` (`_path.py`, `common.py`, `run_coverage.py`), `configs/`, `tests/`, `run_all.sh`. Its `README.md` says how to run it and how to start an experiment from it. Its own tests run from that folder. |
| `experiments/` | The experiments, grouped by topic (`experiments/<topic>/<name>/`), each with its own `README.md`. `TeacherElementTesting/pool_settling`: how many element combinations until each pool holds its own element. `TeacherElementTesting/teacher_overlap`: two tasks with overlapping teachers. |
| `CONVENTIONS.md` | Coding structure, formatting, tests, figures, and the invariants to keep. Read before adding code. |
| `jax-cuda-power9.md` | Build notes for JAX with CUDA on the POWER9 node (cyclops, 4× V100 32 GB), unchanged. |
| `requirements.txt` | Pinned Python dependencies (JAX on CPU, float64) for the laptop and the Xeon, unchanged. |
| `.gitignore`, `LICENSE` | An allowlist ("What git tracks"); the licence of SteadyStateCL. |

## Where each piece came from

| here | SteadyStateCL source | change |
|---|---|---|
| `sscl_core/_x64.py`, `device.py` | same files | docstrings only |
| `sscl_core/gpu.py` (new module name) | `sscl_core/driver.py` | `PINNED_ENV`, `GPU_ENV`, `GPU_MEM_SHARE`, `visible_gpus`, `gpu_memory_gb`, `worker_env` kept; the sweep launcher dropped |
| `sscl_core/pool.py` | `sscl_core/pool.py` | `plan` and `job_bytes` take `state_bytes=` and `cost=` callables instead of importing the μP model; an in-process `chunk` no longer outlives its call; workers read the number of cards from the spool |
| `sscl_core/plotting.py` | `sscl_core/plotting.py` | style, `grid`, `caption`, `save` and its checks, drawing helpers, δ₀ palette kept; readout, model-ladder and κ items dropped; `cell_title` → `title(fig, text)`; `fig_legend(fig, handles, styles)`; `COLORS` added |
| `sscl_core/errors.py` | `knapsack_experiment/pool_settling/scripts/common.py` | `Errors`, `new_fig`, `finish`, `line_handle`, `band`, `write_text`; `finish` lets the legibility warnings through; a theory array of the wrong length is refused |
| `experiment_template/` | layout of `knapsack_experiment/pool_settling/` | new toy model (elements covered by random items); `scripts/common.py`, `run_all.sh`, `pytest.ini`, `tests/conftest.py`, `tests/test_gpu.py` adapted |
| `experiments/TeacherElementTesting/pool_settling/`, `teacher_overlap/` | `knapsack_experiment/` | `_path.py` finds the repo at any depth; script imports and plotting calls adapted to this `sscl_core`; the models and kernels unchanged |

`sscl_core/config.py` is new.  Not copied: SteadyStateCL's own `config.py`, `model.py`, `protocol.py`, `experiments.py`, `replay.py`, `synapse.py`, `nested.py`,
`npmodel.py`, `theory.py`, `halflife.py`, `observe.py`, `io.py`, `results.py` (all bound to the μP model or the old
sweeps), the other experiment folders, and the virtual environment.

## Setup

Python 3.12 on the laptop and the Xeon; JAX in double precision everywhere.

From the root of the repository:

```bash
python3.12 -m venv sscl_env
source sscl_env/bin/activate
pip install -r requirements.txt
```

On the GPU node use the environment of `jax-cuda-power9.md` (`source ~/opt/jax-env.sh`; jax 0.4.28, numpy 1.26) and
do not `pip install -r requirements.txt` there.

## Running

```bash
pytest tests                                          # sscl_core
cd experiment_template
pytest tests                                          # the template (test_gpu.py is skipped without a GPU)
python scripts/run_coverage.py --seeds 5              # in-process, NumPy reference
python scripts/run_coverage.py --backend jax --workers 4
python scripts/run_coverage.py --gpus                 # every card of the GPU node
./run_all.sh --dry-run                                # the commands of the full run
```

`--gpus` alone places a run on the GPU node (no ids: every card), `--workers K` on CPU processes; with neither the
run is in-process.  Results go to `<experiment>/results/`; git ignores them.

## What git tracks

`.gitignore` is an allowlist: everything is ignored except

- `*.py` and `*.ipynb`, in any folder but `results/` and `figures/`;
- the few files the repository needs: every `README.md`, `run_all.sh` and `pytest.ini`, and `requirements.txt`,
  `LICENSE` and `.gitignore`.

So all results stay on this computer: figures (`*.png`), raw arrays (`*.npz`), tables and logs.  So do `CONVENTIONS.md` and
`jax-cuda-power9.md`.  To add a type, add a `!` line to `.gitignore`.  Git cannot ignore by size: clear the output of
a large notebook before adding it.

## Checked on 2026-12-28

On the laptop (macOS, Python 3.12) with the pinned versions of `requirements.txt`: `pytest tests` (51 passed),
`experiment_template: pytest tests` (33 passed, 3 GPU tests skipped),
`experiments/TeacherElementTesting/pool_settling: pytest tests` (55 passed, 3 GPU tests skipped), all three from a
fresh clone, and the `coverage` step of `run_all.sh`
in-process.  **Not run**: the GPU node (jax 0.4.28).  Run `python -m pytest tests/test_gpu.py -v` in
`experiment_template/` on cyclops before the first GPU run.  `teacher_overlap` has no tests; only its `--help` was run.
