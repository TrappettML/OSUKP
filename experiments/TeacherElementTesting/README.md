# TeacherElementTesting

Two teacher–student experiments on gates built from element pools, copied on 2026-12-28 from
`SteadyStateCL/code/SteadyStateCL/knapsack_experiment/` with their results.  The originals are unchanged there.
Write-up: `Writing/Experiment_WriteUps/TeacherElementTesting/TeacherElementTesting.tex`.

| folder | what | status |
|---|---|---|
| `pool_settling/` | how many task combinations until each pool holds its own element (Parts A–C; Part D, loads, not built) | built and run 2026-12-16; `results/` 238 MB |
| `teacher_overlap/` | two tasks against the similarity of their teachers, for no gate, a random gate and an element gate | a record of 2026-12-14, not updated; `results/` 5 MB |

Each folder's README is the original one and is the reference for scripts, flags and output files.  Read them with
these changes in mind:

- **Equation labels.** They cite equations by their labels in the original write-up.  The labels of the element-gate
  section now carry the prefix `EG:` (`poolrate` → `EG:eq:poolrate`, in `ElementGating/ElementGating.tex`); those of
  the shared sections are unchanged (`teacher`, `pop`, `planes`).
- **Paths.** `../../../sscl_env/bin/python` and `writing/Derivations/…` are SteadyStateCL paths.  Here use the
  environment of `Code/README.md`; the repository (the folder that holds `sscl_core/`) is found by walking up.
- **Layout.** The two experiments keep their own layout (`teacher_overlap/` has no JAX kernel, config or tests), not
  that of `experiment_template/`.

## Adapted to this repository's `sscl_core` (2026-12-28)

The models, kernels and analysis are unchanged.  What differs from the SteadyStateCL originals:

| file | change |
|---|---|
| `pool_settling/scripts/_path.py`, `teacher_overlap/scripts/_path.py` | the template's (`find_repo`) |
| `pool_settling/tests/conftest.py` | the template's |
| `pool_settling/scripts/common.py` | `sscl_core.driver` → `sscl_core.gpu`; `P.cell_title` → `P.title`; the error-table colour is `P.COLORS["blue"]` (the same blue); the defaults are read with `sscl_core.config.load_config` |
| `pool_settling/configs/defaults.py` | replaces `configs/pool_settling.yaml` (a dict `CONFIG`); `scripts/make_figures.py`, `tests/test_scripts.py`, `run_all.sh` and the README name it |
| `pool_settling/tests/test_gpu.py` | `sscl_core.driver` → `sscl_core.gpu` |
| `teacher_overlap/scripts/run_two_task.py` | `P.cell_title` → `P.title` |

Checked in this state on Linux with Python 3.10 and JAX 0.4.30 on the CPU: `pool_settling`: `pytest tests`,
55 passed, 3 GPU tests skipped; `teacher_overlap/scripts/run_two_task.py --seeds 2` end to end.  `Code/README.md`
records the same test run on the laptop (Python 3.12).  **Not run**: the full-size runs and the GPU node.
