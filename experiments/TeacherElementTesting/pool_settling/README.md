# pool_settling: how many task combinations until each pool holds its own element

**Status (2026-12-16): built and run.** The specification below (written on 2026-12-15, before any code) is kept as
it was, with the code's answers added: "Files", "Running", "Tests", "Choices made where the specification left room"
and "What the runs gave" replace its "To build" table. `pytest` passes (58 tests, 25 s on the laptop with
`sscl_env`; the 3 GPU tests skip there). Every step of `run_all.sh` was run at the defaults on the laptop CPU with
the JAX kernel, output in `results/`; the GPU path is the same `vmap`'d kernel placed by `sscl_core.pool --gpus` and
was **not** run on a GPU here. Part D is not built. The specification as it was:
`../pool_settling_bak_dec15_before_code.tar.gz`.

A teacher–student experiment on the element gates of the online set-union knapsack write-up
(`writing/Derivations/online_set_union_knapsack/online_set_union_knapsack.tex`, version of December 15,
Section `sec:elgate`). Equations are cited by their labels in that file. Notation is the write-up's: m elements,
s per item, pools p_e of n₀ units, gate g_t = Σ_{e∈E_t} p_e, n̄ = s n₀, effective weights Ω = diag(a)θ, pool map
û_e = Ωᵀp_e/n̄, and Y_{e'e} = û_{e'}·U_e/(D√b_e), what pool e' holds of element e.

## Hypothesis

When training starts, a pool does not hold its element. A trained task only makes the pool maps of its elements
**sum** to its teacher, Σ_{e∈E_t} û_e = Θ_t; how the write is divided among those pools is not fixed by the task.
The hypothesis is that training many items with **different combinations of elements** makes every pool settle on
its own element, û_e → √b_e U_e, and that what matters is which combinations were trained, not how many tasks.

Three questions:

1. Do the pools settle under plain training (every unit of the gate plastic), with no rule added?
2. How many trained tasks, and how many **distinct** combinations, does each pool need to reach a given accuracy?
3. Is the number set by the element sets alone (the ledger), so that it can be predicted without the network?

## What the theory says before any run

**(a) What can be identified (linear algebra, exact).** Stack the pool maps as X ∈ ℝ^{m×D}. A fitted item t gives
ι_tᵀX = Θ_t, with ι_t ∈ {0,1}^m its membership vector. The true maps are the only solution exactly when the
membership vectors of the trained items have rank m. So:

* at least **m distinct combinations** are needed, whatever the training rule;
* any number of tasks drawn from a set of items of rank r < m leaves an (m − r)-dimensional part of the error
  untouched;
* for uniform s-subsets with 0 < s < m the full set of items has rank m.

**(b) How fast plain training gets there (reference, assumes the equal write).** Let Δ = X − X* be the error of
the pool maps. If every active unit receives the same write and the task removes its whole residual, a trained
task applies an orthogonal projection in pool space,

    Δ ← (I − ι_t ι_tᵀ / s) Δ ,                                  (proj)

the step behind eq. `poolstep`. With all elements held and uniform s-subsets, eq. `poolrate` bounds the mean pool
error by a factor 1 − (m − s)/(m(m − 1)) per trained task. Tasks per e-fold, m(m − 1)/(m − s), and tasks to bring
the bound to 10⁻² and 10⁻³ of the starting value:

| (m, s) | factor per task | tasks per e-fold | to 10⁻² | to 10⁻³ |
|---|---|---|---|---|
| (8, 3)  | 51/56   | 11.2 | 49  | 74  |
| (10, 5) | 17/18   | 18.0 | 81  | 121 |
| (16, 3) | 227/240 | 18.5 | 83  | 124 |
| (16, 8) | 29/30   | 30.0 | 136 | 204 |
| (32, 4) | 241/248 | 35.4 | 161 | 241 |

These are bounds on the mean, not predictions of a run. The first number to test is whether the measured settling
time for (8, 3) is near 49 tasks or far below it.

**(c) A prediction per pool from the ledger alone.** Under (proj), after tasks t₁…t_K

    Δ_K = Π_K Δ₀ ,   Π_K = (I − ι_{t_K}ι_{t_K}ᵀ/s) ⋯ (I − ι_{t₁}ι_{t₁}ᵀ/s) ,
    predicted pool error of e:   𝒫_e^pred(K) = [Π_K C₀ Π_Kᵀ]_{ee} ,   C₀ = diag(starting error of each pool).

Π_K is an m×m matrix computed from the element sets only. It gives each pool a number that plays the role of its
confidence, and it is the quantity question 3 compares with the network.

**(d) Where the equal write fails.** With both layers trained a unit's write is proportional to its squared
readout, so (proj) becomes the oblique projection I − Aι ιᵀ/(ιᵀAι), A = diag(A_e), A_e = Σ_{i∈p_e} a_i². Pools
that have learned more write more. Version (c) is therefore computed twice: with A = I, and with the A_e measured
at the start of each task. At large δ₀ the two agree (all a_i² ≈ δ₀).

## Setting

| | |
|---|---|
| Teacher | eq. `teacher`: Θ_t = Σ_{e∈E_t} √b_e U_e, orthonormal directions (eq. `planes`), b_e log-normal with spread σ_b and mean 1/s |
| Student | eq. `net`, both layers trained by eq. `pop` under clock (ii), balance projection to δ₀ on the active units |
| Gates | m disjoint pools of n₀ = ⌊N/m⌋ units, fixed for the run; gate of an item = union of its pools (eq. `elgate`). Every element is held from the start (H ≥ m): no load, no release |
| Stream | items are s-subsets drawn by one of the curricula below; every task is trained (forced admission) |
| Plasticity | plain: every unit of the gate is plastic. No freezing, no per-pool rates (those are Part D) |
| Defaults | N = 200, D = 4N, (m, s) = (8, 3), n₀ = 25, σ_b = 0.5, λ = 4, n_s = 40, δ₀ = 0, σ₀ = 1, 20 seeds, 400 tasks |

State is held as explicit weights (θ, a), as in `teacher_overlap/`, because the weight analysis needs the rows.
The order-parameter kernel of `random_gating/` (Q, a, R) gives the same Y and can be used for the large sweeps.

*As built:* explicit weights in both backends. `pool_settling.py` is the NumPy reference (one seed); `jax_kernel.py`
is the same step in JAX float64, `vmap`'d over the seeds of a cell, `lax.scan` over chunks of tasks; both train
only the n̄ rows of the gate, which is the literal masked step of eq. `pop` (fact (iii) of Section `sec:dict`,
checked against the literal step in `tests/test_kernel.py`: 2·10⁻¹⁴ in the earlier runs, 10⁻¹¹ asserted). The order-parameter kernel was not needed:
the largest sweep cells (N = 800: (32, 4), and n₀ = 100) take 2–5 min for 20 seeds × 400 tasks on the laptop CPU.

## What is measured, after every trained task

For every pool e (not only those in the gate):

| quantity | definition | settled value |
|---|---|---|
| own read | Y_ee | 1 |
| cross-talk | Σ_{e'≠e} b_{e'} Y_{ee'}² / b_e | 0 |
| alignment | cos(û_e, U_e) = û_e·U_e / (\|û_e\| √D) | 1 |
| pool error | 𝒫_e = \|û_e − √b_e U_e\|² / (D b_e), eq. `poolerr` per pool | 0 |
| off-dictionary part | (\|û_e\|² − Σ_{e'} (û_e·U_{e'})²/D) / (D b_e): what the pool holds outside the span of the elements (starting noise) | 0 |
| unit spread | over units i ∈ p_e, the distribution of cos(Ω_i, U_e): whether the whole pool or a few units carry the element | reported, no target |

For the network: loss on arrival and after training (eq. `loss`), the full matrix Y (m×m), A_e per pool.

From the ledger, with no network: the count c_e of trained tasks containing e, the number of distinct combinations
containing e, the rank of the membership vectors trained so far, and 𝒫_e^pred of (c), both versions.

**Settling time.** T_e(ε) is the first task after which 𝒫_e stays below ε for the rest of the run, ε ∈ {10⁻¹,
10⁻², 10⁻³}. It is reported three ways: in trained tasks, in tasks containing e, and in distinct combinations
trained so far. T(ε) = max_e T_e(ε) is the settling time of the student.

## Parts

**A. Random stream (the main run).** Uniform s-subsets, defaults. Questions 1 and 2.
* 𝒫_e against task number, one curve per pool, mean ± s.e. over seeds; the bound of (b) and the two predictions
  of (c) on the same axes.
* Histogram of T_e(ε) in the three units.
* Y as a heat map at tasks 1, 5, 10, 20, 50, 100, 400.
* Scatter of measured 𝒫_e against 𝒫_e^pred, all pools, tasks and seeds.

**B. Curricula: is it the combinations?** Same number of tasks (400) in each, so only the element sets differ.

| curriculum | items used | rank | expectation from (a) |
|---|---|---|---|
| B1 one item | the same item every task | 1 | the three pools hold an equal share of the sum; never settle |
| B2 two blocks | m = 6, s = 3: only {1,2,3} and {4,5,6} | 2 | never settle |
| B3 rank m − 1 | all s-subsets of elements 1…m−1, and pool m in one fixed item | m − 1… | see note |
| B4 minimal | m items with independent membership vectors, cycled | m | settle; slowest full-rank case |
| B5 chain | consecutive windows {1,2,3}, {2,3,4}, … cyclically | m if gcd(s, m) = 1 | settle; tests an ordered sweep |
| B6 random | uniform over all C(m, s) items (Part A) | m | settle |

Note on B3: choose the item set so that its rank is exactly m − 1 and state which direction of pool space is left
out; the prediction is that the error along that direction stays at its starting value while the rest goes to 0.
In every curriculum the plateau of 𝒫_e is predicted by Π_K, so B1–B3 test (c) where it does **not** go to zero.

*As built (B3, `--curriculum tied`):* the table's construction (all s-subsets of 1…m−1, and pool m in one fixed
item) has rank m, since the one item holding m adds e_m. `tied` draws uniformly from the s-subsets that hold
elements 0 and 1 **both or neither** (needs 2 ≤ s ≤ m − 2): rank m − 1, every pool trained, and the direction left
out is v = (e₀ − e₁)/√2. The error Δ₀ − Δ₁ of pools 0 and 1 keeps its starting value; both pools end on the same
map, (√b₀U₀ + √b₁U₁)/2 when they start empty. B2 (`blocks`) needs s | m and is run at (6, 3). The rank of each
curriculum is computed from its items (`curricula.rank`) and printed with every run; `chain` has rank m only when
gcd(s, m) = 1, so it is m = 8 at (8, 3).

**C. Scaling.** Random stream at (m, s) ∈ {(8,3), (10,5), (16,3), (16,8), (32,4)} with n₀ = 25 (N = m n₀), and at
(8, 3): n₀ ∈ {1, 5, 25, 100}; δ₀ ∈ {0, 1, 10, 100}; λ ∈ {1, 2, 4, 8}; σ₀ ∈ {0.1, 1}. Reported: fitted decay factor
of the mean pool error per task against 1 − (m − s)/(m(m − 1)), and T(10⁻²) against m(m − 1)/(m − s).

*As built:* σ₀ ∈ {0.3, 1}. At σ₀ = 0.1 and δ₀ = 0, clock (ii) diverges in every seed (see "Choices"), so 0.3 takes
its place.

**D. Loads (second stage, after A–C).** Settle as in A, then release one element, reset its pool and train on.
Tasks until the student is settled again, for three plasticity rules on the load task: plain; held pools frozen
(separate forward and plastic gates); per-pool plasticity falling with use. Then the same with two elements
loaded in one task. This part needs Algorithm `alg:elgate` and is where capacity (m > H) enters.

## Checks the code must pass

1. Identity: after every trained task Σ_{e∈E_t} û_e = Θ_t up to the leftover (1 − α), and Ω changes only inside
   the gate (facts (i)–(iii) of Section `sec:dict`).
2. With δ₀ = 100 the measured 𝒫_e equals 𝒫_e^pred (A = I) within sampling error at every task.
3. B1: the trained item's loss goes to 0 while 𝒫_e of its three pools stays at the Π_K plateau.
4. Part A reproduces the write-up's check (loss on arrival about 5·10⁻³ of the value over tasks 31–100).

*As built:* every check is a test in `tests/test_checks.py` at small size (seconds), and a row of
`checks_<cell>_errors.txt` in every run of `run_stream.py` at full size. Check 2 at small size needs n₀ = 25: at
n₀ = 5, δ₀ = 100, the small per-task differences compound and the last decades (𝒫 ≈ 10⁻⁸) are off by up to 9 %; at
n₀ = 25 by 3 %. "Within sampling error" is read as |𝒫/𝒫^pred − 1| < 5 % wherever 𝒫^pred > 10⁻⁸.

## What would count as an answer

* **Hypothesis holds** if in B4–B6 every 𝒫_e falls below 10⁻² and stays there, and in B1–B3 it does not, with the
  plateaus given by Π_K.
* **"How many combinations"** is then reported as: the minimum (m, from the rank), the measured T(ε) in distinct
  combinations for B4, B5 and B6, and the fitted tasks per e-fold against m(m − 1)/(m − s).
* **Ledger-only confidence** holds if measured 𝒫_e tracks 𝒫_e^pred across pools and tasks; the gap between the
  A = I and the measured-A versions says how much the unequal write matters at δ₀ = 0.

## Files

| file | does |
|---|---|
| `pool_settling.py` | `Run` (one cell × seed), setup (teacher, pools, student), one task of training (literal and gate-rows), the balance projection, the per-pool measurements, Π_K from a list of element sets (`ledger_maps`, `predict`), the bound of eq. `poolrate`; the NumPy backend and `run_job` (the job function of `sscl_core.pool`) |
| `jax_kernel.py` | the same simulation in JAX float64, `vmap` over seeds, `lax.scan` over chunks of tasks (`MUP_CHUNK` / `--chunk`, default 50); the GPU path |
| `curricula.py` | the item sequences B1–B6 (`one blocks tied minimal chain random`, also `--curriculum B1` … `B6`, `A`), each with its rank; the ledger (counts c_e, distinct combinations, rank so far) |
| `analysis.py` | per-pool quantities from the records (own read, cross-talk, alignment, 𝒫_e, off-dictionary part), the two predictions, settling times in the four units, the fitted decay factor |
| `scripts/run_stream.py` | Parts A and B: `--curriculum`, `--m --s --n0 --delta0 --lam --seeds --tasks` (and `--D --sigma_b --sigma0`); the checks; then the figures |
| `scripts/run_scaling.py` | Part C (`--sweep ms n0 delta0 lam sigma0`, values in `configs/defaults.py`, `scaling:`) |
| `scripts/make_figures.py` | the figures of Part A for every cell of a results folder, one standalone file each, `tables/settling_<cell>.csv` (one row per pool, seed and ε), and the curricula comparisons |
| `scripts/common.py` | arguments, placement, cells on disk, the `Errors` table of equation against simulation, figure helpers |
| `configs/defaults.py` | the defaults of "Setting" and the Part C sweeps |
| `run_all.sh` | every step below, every parameter written out |
| `tests/` | the four checks at small size, the kernel against the literal equations and NumPy against JAX, the ledger maps, the curricula, every script end to end, and the GPU tests |

NumPy and matplotlib for the reference; JAX for the batch, on the CPU or the GPUs, as the other experiments.

## Running

From this folder, with the repository's environment (`../../../sscl_env/bin/python`):

    ./run_all.sh                                         # Parts A–C on every GPU of the node (JAX); 16 min in-process on the laptop CPU
    PY=../../../sscl_env/bin/python PLACE="" BACKEND=jax ./run_all.sh     # the laptop, in-process
    python scripts/run_stream.py                         # Part A at the defaults (NumPy, one seed at a time)
    python scripts/run_stream.py --backend jax           # the same, seeds batched (≈ 7× faster on a CPU)
    python scripts/run_stream.py --curriculum B1 B3 B4 B5 B6 --gpus
    python scripts/run_stream.py --curriculum blocks random --m 6 --s 3 --gpus
    python scripts/run_scaling.py --sweep ms --gpus
    python scripts/make_figures.py --dir results/stream  # redraw without rerunning

Placement is `sscl_core.pool`'s, as in `random_gating/` and `muP_experiment/`: `--gpus [ids]` (every visible card
when no id is given), `--per-gpu`, `--workers n` (CPU processes), `--chunk` (tasks per device call), `--split k`
(cut a cell's seeds into k jobs). `--backend auto` (default) is `jax` with `--gpus` and `numpy` without; `numpy`
runs one job per seed. A cell is one curriculum at one grid point, named `random_m8_s3_n25_d0_lam4` (`_sig…`,
`_sb…`, `_D…` added when σ₀, σ_b, D/N are not the defaults). Output, `results/stream/` and `results/scaling/` by
default (`--out`):

| file | holds |
|---|---|
| `cells/<cell>.npz` | every record of every seed: the per-pool state after every task (K = ΔU/D, G = ΔΔᵀ/D, off-dictionary part, \|û_e\|², A_e, cos(Ω_i, U_e)), the losses before and after each task, ā², the identity residual, the change of Ω outside the gate, and the runs |
| `checks_<cell>_errors.txt` (+ `_rel.png`, `_abs.png`) | the checks, equation against simulation, one row each |
| `checks_<cell>_measured.txt` | rank, distinct combinations, tasks per e-fold, T_e(ε) in the four units, 𝒫 at the end, loss on arrival in bins |
| `figures/*.png`, `tables/*.csv` | `make_figures.py`, listed in its docstring |
| `scaling.csv`, `scaling_errors.txt`, `scaling_measured.txt`, `figures/efold_ms.png`, `settle_ms.png`, `factor_<sweep>.png` | Part C |

## Tests

    ../../../sscl_env/bin/python -m pytest -q -p no:cacheprovider tests      # 58 tests, ≈ 25 s; GPU tests skip without a GPU
    python -m pytest tests/test_gpu.py -v                                    # on a GPU node

| file | checks |
|---|---|
| `test_checks.py` | the four checks above, and the answer at small size (random, chain, minimal settle below 10⁻²; one, blocks, tied stop at the Π_K plateau) |
| `test_kernel.py` | the setup; gate rows = the literal masked step; JAX batch = NumPy (three curricula, δ₀ = 0, 0.5); `run_job` on both backends and in worker processes; the projection; every measurement against its definition |
| `test_theory.py` | the README's bound table; Π_K against the Kaczmarz step it stands for; equal write = orthogonal projection; eqs. `poolstep`, `poolrate`; what is identified (rank m → 0, rank m − 1 → the projector on v); settling time; the fit |
| `test_curricula.py` | ranks, the direction `tied` leaves out, sequences (prefix-stable, uniform), the ledger |
| `test_scripts.py` | every script end to end on a tiny grid, both backends write the same cell, B2 refuses s ∤ m |
| `test_gpu.py` | float64 on the card, the batch on the card = NumPy, `pool.run_jobs --gpus` = in-process |

## Choices made where the specification left room

* **Predictions.** Π_K uses the leftover of eq. `theta`, P_k = I − α w ιᵀ with α = 1 − (1 − λ/n_s)^{n_s} (0.9852 at
  λ = 4), not α = 1: the task removes α of its residual, not all of it. w = ι/s (A = I) or A⊙ι/(ιᵀAι) with A_e
  measured at the start of each task. C₀ is the full matrix ΔΔᵀ/D at the start, not only its diagonal: the
  starting errors of different pools overlap by O(D^{−1/2}) (up to 11 % of the diagonal at δ₀ = 100, where the
  starting û_e are large). With the diagonal alone the δ₀ = 100 prediction is off by 2 % (median) and up to 13 %;
  with the full matrix it is exact to 0.8 % (Part A at δ₀ = 100, below).
* **Settling time.** T_e(ε) = first k with 𝒫_e(k') < ε for all k' ≥ k up to the last task; a pool above ε at the
  end has no T_e (NaN, reported as "not settled"), and so does a run that diverged. Reported in trained tasks, tasks
  containing e, distinct combinations so far, and distinct combinations containing e.
* **Fitted factor.** exp of the slope of log(Σ_e b_e𝒫_e/Σ_e b_e) over the tasks where it is between 10⁻¹ and 10⁻⁸
  of its start; none (NaN) when it falls by less than two decades there (the plateaus of B1–B3).
* **Realized fraction** 1 − √(L_after/L_before), compared with α, only over tasks whose loss on arrival is above
  10⁻²⁰ of the value (B1 is at rounding after a few tasks).
* **Clock (ii)** sets hη from ā² at the start of each task, as Section `sec:net` says. With δ₀ = 0 and σ₀ = 0.1
  (the specification's Part C value) ā² starts at 0.01 and grows within the first task faster than that step
  allows: hη ā² reaches 10⁴⁴ and the weights become NaN in every seed (the NumPy reference does the same, so it is the rule, not
  the code). Such runs are flagged `DIVERGED` in the measured texts, their pools count as not settled, and the
  fit is NaN. At σ₀ = 0.3, hη ā² peaks near 0.9 within the first task and the run is stable; so is σ₀ = 0.1 with
  δ₀ = 1. The Part C sweep is therefore σ₀ ∈ {0.3, 1}, not {0.1, 1}. At σ₀ = 0.3, ā² still grows within the first
  tasks (0.09 at task 1, 0.40 at task 2), so the realized fraction of tasks 1–5 is as low as 0.52 (0.74 on
  average at task 1) against α = 0.985; from task 6 on it is at least 0.958. Re-reading ā² every step is not built.
* **Seeds.** The teacher, the student and the pools of seed k are the same in every curriculum at a grid point; the
  sequence of tasks depends on the curriculum. `random` draws its tasks in blocks of 1024, so a longer run of the
  same seed starts with the same tasks.

## What the runs gave

Every step of `run_all.sh` at the defaults (N = 200, D = 800, (m, s) = (8, 3), n₀ = 25, σ_b = 0.5, λ = 4, δ₀ = 0,
σ₀ = 1; 20 seeds, 400 tasks), on the laptop CPU with the JAX kernel, in-process, on 2026-12-16:
`PY=../../../sscl_env/bin/python PLACE="" BACKEND=jax ./run_all.sh`, 16 min in all (Part A 23 s, the four curricula
62 s, Part C 13.3 min). Everything is in `results/` (237 MB with the cells): `results/stream/` (Parts A and B: 9
cells, their checks, 138 figures each with its data as `.npz`, 12 tables), `results/scaling/` (Part C: 15 cells),
and the log of every step in `results/logs/run_all_20261216_070021/`. Every cell is identical, array for array, to
the first full run (December 15, in a scratch folder); that run's σ₀ = 0.1 cell is replaced by σ₀ = 0.3. Numbers
are mean (s.e.) over seeds.

**The four checks, at full size.**

1. Identity: |Θ̂_t − Σ_{e∈E_t} û_e| ≤ 3.2·10⁻¹⁵ over every task; Ω outside the gate changes by exactly 0. The
   realized fraction 1 − √(L_after/L_before) is 0.988 on average, 0.976 at the smallest, against α = 0.985.
2. δ₀ = 100, random stream: |𝒫_e/𝒫_e^pred − 1| (A = I) has median 4·10⁻⁴ and is at most 0.8 % over every pool,
   task and seed where 𝒫^pred > 10⁻⁸; the fitted factor equals the prediction's to 3·10⁻⁶.
3. B1: the item's loss after the last task is 4·10⁻³³ of its value; its three pools stop at 𝒫 = 0.718 (mean over
   the three and the seeds; Π_K with the measured A: 0.712) at δ₀ = 0 and 1.734 (1.734) at δ₀ = 100, within 2.5 %
   of Π_K at every task; the other five pools change by at most 4·10⁻¹⁶ (rounding).
4. Loss on arrival over the value, tasks 31–100: 4.4·10⁻³ (0.4·10⁻³), the write-up's 5·10⁻³; tasks 1–10: 0.60,
   11–30: 0.13, 101–300: 6·10⁻⁷.

**Questions 1–2: who settles, and after how many tasks and combinations** ((8, 3) unless marked; T(10⁻²) =
max_e T_e(10⁻²), the student; T_e columns are means over pools and seeds; e-fold: tasks per e-fold of
Σ_e b_e𝒫_e, measured / Π_K with A = I / Π_K with the measured A):

| curriculum | rank | largest 𝒫_e at task 400 (Π_K, measured A) | T(10⁻²), tasks | T_e(10⁻²): tasks / tasks with e / distinct combinations | e-fold |
|---|---|---|---|---|---|
| B6 = A, random | 8 | 1.3·10⁻¹⁸ | 50.8 (1.8) | 39.8 / 15.1 / 28.8 | 8.5 / 7.8 / 8.3 |
| B5 chain | 8 | 5.5·10⁻⁵ (5.2·10⁻⁵) | 174.9 (3.3) | 145.2 / 55.4 / 8 | 42.9 / 40.4 / 42.4 |
| B4 minimal | 8 | 1.1·10⁻² (1.3·10⁻²) | 246.7 (18), 14 of 20 seeds; 18 of 160 pools still above 10⁻² | 172 / 64 / 8 | 55 / 56 / 57 |
| B3 tied | 7 | 0.74 (0.73), pools 0 and 1 | never; the other six pools settle (T_e 39.1) | — | — |
| B1 one item | 1 | 1.035 (1.034) | never | — | — |
| random, (6, 3) | 6 | 1.8·10⁻²³ | 42.9 (1.4) | 34.2 / 17.2 / 15.9 | 7.1 / 6.4 / 6.8 |
| B2 blocks, (6, 3) | 2 | 0.99 (0.98) | never | — | — |

* **The hypothesis holds** as stated under "What would count as an answer": in B4–B6 every pool falls below 10⁻²
  and stays there (B4 has not got there by task 400 in 6 of 20 seeds, still falling at its rate), and in B1–B3 it
  does not, at the plateau of Π_K: within 1 % at task 400 for the largest pool; over every task within 2.5 % in B1
  and B2, and within 5.5 % for pools 0 and 1 of B3 (measured A; 18 % with A = I, during the first tasks).
* **"How many combinations":** at least m = 8 (the rank), and B4 and B5 settle with exactly those 8. But the
  number of distinct combinations is not what sets the time. With 8 items, B5 needs 145 tasks per pool, B4 172;
  the random stream needs 40 tasks, by when it has drawn 29 distinct combinations, 11 of them holding the pool.
  Which combinations, and how they are interleaved, sets the contraction rate of Π_K; the count of tasks
  containing e is 15 for random against 55–64 for the cycled curricula.
* **The bound.** The random stream settles faster than eq. `poolrate`'s factor (8.5 tasks per e-fold against
  11.2), and T(10⁻²) = 50.8 tasks for the slowest pool is next to the 49 tasks in which the bound brings the mean
  to 10⁻². Part C (below) holds the same picture at every (m, s).
* **Question 3, ledger-only confidence:** the rate is predicted from the element sets alone: the fitted factor
  per task of the measured Σ_e b_e𝒫_e is within 1 % of Π_K with A = I and 0.4 % with the measured A in Part A,
  and within 0.1 % in B4 and B5. Pool by pool and task by task the A = I prediction is off by 72 % (median over
  pools and tasks, random stream, δ₀ = 0) and the measured-A one by 25 %: the network contracts slightly slower
  than Π_K (8.5 against 7.8 tasks per e-fold), and over 20 decades of 𝒫 that compounds. At δ₀ = 100 (equal write)
  both are exact (check 2). On the plateaus of B1–B3 the predictions hold to 1–2 % at task 400.

**Part C (random stream; tasks per e-fold measured / bound m(m − 1)/(m − s); T(10⁻²) in tasks / the bound's tasks
to 10⁻²; every cell settles in 20 of 20 seeds):**

| sweep | value | e-fold | T(10⁻²) | fitted factor against Π_K, A = I / measured A |
|---|---|---|---|---|
| (m, s) | (8, 3) | 8.5 / 11.2 | 50.8 / 49.2 | +1.0 % / +0.4 % |
| | (10, 5) | 14.0 / 18.0 | 80.7 / 80.6 | +0.7 % / +0.3 % |
| | (16, 3) | 16.6 / 18.5 | 107.5 / 82.7 | +0.1 % / +0.1 % |
| | (16, 8) | 24.7 / 30.0 | 150.1 / 135.8 | +0.6 % / +0.1 % |
| | (32, 4) | 33.9 / 35.4 | 211.4 / 160.8 | +0.1 % / +0.0 % |
| n₀ at (8, 3) | 1, 5, 25, 100 | 9.1, 8.6, 8.5, 8.5 | 56, 52, 51, 53 | +1.8 / +0.4 % at n₀ = 1; ≤ 1.2 / 0.5 % otherwise |
| δ₀ | 0, 1, 10, 100 | 8.5, 8.2, 7.9, 7.8 | 51, 49, 50, 55 | from +1.0 / +0.4 % at δ₀ = 0 to 0.0 % at δ₀ ≥ 10 |
| λ | 1, 2, 4, 8 | 10.8, 8.9, 8.5, 8.5 | 61, 53, 51, 51 | ≤ 1 % / ≤ 0.4 % |
| σ₀ | 0.3, 1 | 9.3, 8.5 | 55, 51 | +1.9 / +0.6 % at σ₀ = 0.3; +1.0 / +0.4 % at 1 |

The bound holds in every cell (the measured factor is below it; at λ = 1 equal within 0.05 %: there α = 0.65 and
each task removes only that much). T(10⁻²), the slowest pool, is at the bound's time for the mean at (8, 3) and
(10, 5) and 10–30 % above it at m = 16 and 32: the mean is not the max. n₀ hardly matters (one unit per pool
settles nearly as fast as a hundred), and neither does λ beyond 2. The equal write (large δ₀) contracts slightly
faster than δ₀ = 0 and is exactly Π_K; its T(10⁻²) is longer (55 tasks) because the larger starting readout puts
more starting error in the pools. A smaller start (σ₀ = 0.3) contracts slower, 9.3 tasks per e-fold against 8.5;
Π_K with the measured A is slower there too (0.890 against 0.885 per task), so most of the difference is in A.

## Not covered

Elements that are not given and must be inferred; correlated element directions; replay; admission by score. The
standalone run of December 15 (one load after settling: plain training put 0.18 of the new element in the new
pool and 0.41 in each held pool) is the motivation for Part D and is to be redone there.

**Part D (loads) is not built**: it needs Algorithm `alg:elgate` (release, reset, separate forward and plastic gates)
and was left for the second stage, as this file says.
