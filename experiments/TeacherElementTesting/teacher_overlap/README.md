# teacher_overlap: two tasks against the similarity of their teachers

> **Status 2026-12-14: a record, not updated.**  The teacher here is the current one (a sum of element directions,
> eq. `teacher`), and both layers are trained.  The comparison curve, however, is the "key-held model" (the same
> loop with the readout frozen), and Sections `sec:keyheld` and `sec:next-gates (a)–(b)` cited below were removed
> from the write-up on 2026-12-14: it now states only identities of the trained network and measurements on it.
> Read "theory" below as "the same network with the readout frozen".  The stream experiment of the current
> write-up is `../random_gating/`; its gates built from the element set (`run_pools.py`, eq. `poolweight`) are
> the `element` gate here at β = 1, except that a gate there takes the whole pool of each of its elements.

A two-task check of the student–teacher setting of the online set-union knapsack write-up
(`writing/Derivations/online_set_union_knapsack/online_set_union_knapsack.tex`, version of December 12, Section
sec:tasks), before any stream. It is the experiment of `gating_mft/scripts/run_overlap.py` (December 13) redone with
the write-up's **current teacher: a sum of random element directions**, with no phase and no frequency anywhere, and
its trained student. Equations are cited by their labels in the write-up.

## Setting

| | |
|---|---|
| Elements | m random directions U_e ∈ ℝ^D, drawn once per seed as Gaussian vectors and orthonormalised to U_e·U_e'/D = δ_ee' (eq. planes, "a fixed dictionary of m orthonormal directions"); amplitudes b_e ∝ exp(σ_b ζ_e), ζ_e ~ N(0, 1), mean 1/s |
| Teacher | Θ = Σ_{e∈E} √b_e U_e, ψ_e = Θ·U_e/D = √b_e 1[e∈E], B = Σ_{e∈E} b_e (eq. teacher): a function of the element set alone, so a shared element is a shared target, always with the same sign |
| Teacher similarity | ρ = Θ₁·Θ₂/(\|Θ₁\|\|Θ₂\|) = Σ_{e∈E₁∩E₂} b_e / √(B₁B₂); o/s when σ_b = 0 |
| Student | Θ̂ = θᵀκ/n̄, κ = g ⊙ a (eq. net), θ ∈ ℝ^{N×D} held explicitly; both layers trained by eq. pop under clock (ii) (n_s steps, hη ā² = λ/n_s), μP gauge projection to diag(aaᵀ − Q) = δ₀ on the active units; a⁽⁰⁾ = ε ⊙ (δ₀ + diag Q⁽⁰⁾)^{1/2} |
| Theory | the key-held model (Section sec:keyheld, A1): the same loop with the readout frozen at a⁽⁰⁾, run on the same draws (dashed in every panel); its closed form at D → ∞ is `teacher_overlap.keyheld_closed` |
| Gates | `none` (every unit); `random`, a uniform n̄ = fN set (eq. gate, the write-up's gate); `element`, task-informed (Section sec:next-gates (a)–(b)): pools of N/m units per element, each pool in a fixed random order (rank r_i), score √β ζ + √(1−β) χ with ζ_i = √(3m/s) 1[e(i)∈E] (1 − r_i/N_e), top n̄, ties broken by a fixed per-unit order. At β = 1 a task gets the first ≈ n̄/s units of each of its elements' pools, the same units for every task holding the element |

Task 1 is a uniform s-subset E₁. Task 2 comes in s + 1 versions sharing o = s, …, 0 elements with E₁ (o = s is task
1 again). Each seed trains task 1, then each version of task 2 from the network task 1 left. Error of task j:
|Θ̂_j − Θ_j|²/(D B_j) (1 = zero output); signal x_j = Θ_j·Θ̂_j/(D B_j) (eq. x). **Transfer** is task 2 at the
switch, **retention** task 1 at the end.

Changes from `gating_mft/scripts/run_overlap.py`: the teacher is the write-up's sum of random element directions
(no frequency planes, no phase); the notation is the write-up's (m elements, s per task, θ, λ, n_s); amplitudes are
log-normal, so the x axis is the teacher similarity ρ and not a count; training is clock (ii) with the gauge
projection; the structured (phase-tuned) gate is replaced by the phase-free element gate; every quantity is compared
with the key-held model, and a table gives theory, simulation and error.

## Run

From `knapsack_experiment/`. NumPy and matplotlib only (no JAX, no SciPy); about 50 s for the defaults.

```bash
python teacher_overlap/scripts/run_two_task.py                          # N = 200, (m, s) = (8, 3), f = 0.1, 10 seeds
python teacher_overlap/scripts/run_two_task.py --m 10 --s 5 --f 0.2     # the element counts of run_overlap.py
python teacher_overlap/scripts/run_two_task.py --delta0 100             # key-held model should be exact
python teacher_overlap/scripts/run_two_task.py --sigma-b 0              # equal amplitudes: ρ = o/s
python teacher_overlap/scripts/run_two_task.py --gate element --beta 0.5         # a noisier element gate
```

Defaults are the write-up's Table params: N = 200, D = 4N, (m, s) = (8, 3), f = 0.1, σ_b = 0.5, λ = 4, n_s = 40
(α = 0.9852), δ₀ = 0, σ₀ = 1, 10 seeds.

## Output (`results/two_task/`)

One cell per run, named `N…_m…_s…_f…_sb…_lam…_d…` (e.g. `N200_m8_s3_f0.1_sb0.5_lam4_d0`).

* `figures/<cell>/`: one standalone figure per (kind, gate), 12 per cell, each with its own title, legend and
  caption, and an `INDEX.md` listing them. Kinds:
  * `task1_error_<gate>.png`, `task2_error_<gate>.png`: the error of task 1 / task 2 over both tasks, one curve per
    number of shared elements (solid: trained student, band ±1 s.e.; dashed: key-held model);
  * `vs_rho_error_<gate>.png`, `vs_rho_signal_<gate>.png`: error and signal of task 1 at the end (●) and task 2 at
    the switch (□) against ρ (dashed grey: key-held model).

  Gates are `none`, `random`, `element`. Each figure scales to its own data, so compare gates by their axes.
* `figdata/<cell>/<same stem>.npz`: the arrays each figure plots, per seed (`sim_*`, `keyheld_*`, `rho`,
  `shared`, `step`, key overlap `key_overlap_O12`).
* `tables/two_task_<cell>.csv`: one row per (gate, o, quantity): theory (key-held), simulation ± s.e., error
  (simulated minus theory, paired on the same draws), relative error.
* `log_*.txt`: the printed tables of the three runs below.

## Results (December 14, 10 seeds)

**Defaults, (m, s) = (8, 3), f = 0.1** (cell `N200_m8_s3_f0.1_sb0.5_lam4_d0`), versions at ρ = 1, 0.66, 0.33, 0:

* *No gate.* Transfer and forgetting are both linear in ρ: task 2 starts at 0.68, 1.36, 2.09 and task 1 ends at
  0.70, 1.37, 2.11 (key-held 1 − 2αρ + α²B₁/B₂ → 2(1 − ρ)); the trained student is within 0.03 of the key-held
  model throughout.
* *Random gate (n̄ = 20).* Retention is good (task-1 error ≤ 0.07) but transfer is small: signal x₂ at the switch is
  α O ρ ≈ 0.11 ρ, because two random gates share only ≈ f of their units. The trained student forgets more than the
  key-held model (task-1 error 0.070 against 0.009 for the same task again) and overshoots its signal (x₁ = 1.25
  against 1.08): with the readout learning, task 2 also rewrites the readout of the shared units.
* *Element gate (β = 1).* Transfer follows the shared elements: task 2 starts at 0.61 and 0.95 for ρ = 0.66 and 0.33
  (key-held 0.60, 0.94). Forgetting is zero at both ends (separate units at o = 0, the same gate at o = s) and peaks
  in between (0.36 at ρ = 0.66, 0.19 at 0.33), where the shared units also learn the new elements of task 2. Here the
  key-held model is 0.08–0.10 low: the trained readout spreads more of task 2 onto task 1's units.

**(m, s) = (10, 5), f = 0.2**, the element counts of the December 13 run: the element gate starts task 2 at 0.35,
0.67, 0.85, 1.00 for 4, 3, 2, 1 shared (ρ = 0.81, 0.60, 0.42, 0.17), against 0.37, 0.66, 0.86, 0.98 for the
structured gate of `run_overlap.py` at the same phase: the two agree, since a shared frequency at the same phase was
already a shared target. The random gate starts the same task at 0.62 and forgets 0.09–0.13 (key-held 0.03–0.06).

**δ₀ = 100**: simulation minus key-held model ≤ 7·10⁻⁴ on every quantity, as the write-up predicts for the
large-imbalance student. The untrained output is large there (|Θ̂(0)|²/D ≈ σ₀²(δ₀ + σ₀²)/n̄ ≈ 5 for n̄ = 20), so
errors at the switch are dominated by it.

**Closed form.** The seed mean of key-held minus `keyheld_closed` is within 2.4 s.e. in all three runs. Per seed
they differ by the fluctuation of the untrained output at finite D, which grows with ā² = δ₀ + σ₀² and shrinks as D
grows.

## Not done

Partial similarity (correlated element directions, the write-up's later variant); a sweep
of β for the element gate; δ₀ between 0 and 100.
