#!/usr/bin/env bash
# run_all.sh — every script of pool_settling, Parts A–C of README.md, at the defaults of its "Setting" table
# (Section sec:elgate of writing/Derivations/online_set_union_knapsack/online_set_union_knapsack.tex, 2026-12-15).
#
# Every parameter is written out below (nothing is left to a script default), so this file is the one place
# to check them.
#
# Usage (from anywhere; it runs in this folder):
#   ./run_all.sh                          every step, in order, on every GPU of the node (JAX kernel)
#   ./run_all.sh stream curricula         only these steps, in the order given
#   ./run_all.sh --dry-run                print the commands, run nothing
#   ./run_all.sh --list                   the step names
#   PLACE="--workers 4" ./run_all.sh      CPU workers instead of the GPUs ("" = in-process, e.g. the laptop)
#   BACKEND=numpy PLACE="" ./run_all.sh   the NumPy reference, one seed at a time (slow: ~15 ms a task at N = 200)
#   OUT=/scratch/ps ./run_all.sh          results somewhere other than results/
#   nohup ./run_all.sh > run_all.out 2>&1 &
#
# Logs: $OUT/logs/run_all_<date>_<time>/<NN>_<step>.log and summary.txt (exit code, wall time, command of
# every step).  A failed step is reported and the next one still runs; the exit code is 1 if any step failed.

(( BASH_VERSINFO[0] >= 4 )) || { echo "run_all.sh needs bash ≥ 4" >&2; exit 1; }
set -u
set -f
cd "$(dirname "$0")" || exit 1

PY=${PY:-python}
PLACE=${PLACE---gpus}                    # every card of the node (sscl_core.pool)
BACKEND=${BACKEND:-auto}                 # auto: jax with --gpus, numpy without
OUT=${OUT:-results}
SEEDS=20; TASKS=400
m=8; s=3; N0=25                          # N = m n0 = 200, D = 4N
LAM=4                                    # n_s = 40, α = 0.9852
SIGMA_B=0.5
NET="--D 4 --sigma_b $SIGMA_B --sigma0 1 --lam $LAM --tasks $TASKS --seeds $SEEDS --backend $BACKEND"
STREAM="$OUT/stream"

declare -A CMD
STEPS=(stream curricula blocks delta0_100 scaling figures)
# A: the random stream (= B6)
CMD[stream]="scripts/run_stream.py --curriculum random --m $m --s $s --n0 $N0 --delta0 0 $NET --out $STREAM"
# B at (8, 3): one item, rank m − 1 (elements 0 and 1 always together), minimal, chain; compared with A in one figure
CMD[curricula]="scripts/run_stream.py --curriculum one tied minimal chain --m $m --s $s --n0 $N0 --delta0 0 $NET --out $STREAM --no-figures"
# B2 needs s | m: (6, 3), N = 150, beside the random stream at the same point
CMD[blocks]="scripts/run_stream.py --curriculum blocks random --m 6 --s 3 --n0 $N0 --delta0 0 $NET --out $STREAM --no-figures"
# check 2 at full size (A = I prediction exact) and the B1 plateau with equal writes
CMD[delta0_100]="scripts/run_stream.py --curriculum random one --m $m --s $s --n0 $N0 --delta0 100 $NET --out $STREAM --no-figures"
# C: (m, s) at n0 = 25; at (8, 3) n0, δ0, λ, σ0 one at a time (the values are in configs/defaults.py)
CMD[scaling]="scripts/run_scaling.py --m $m --s $s --n0 $N0 --delta0 0 $NET --out $OUT/scaling"
# every figure and table of $OUT/stream, the curricula comparisons included
CMD[figures]="scripts/make_figures.py --dir $STREAM"

DRY=0; SEL=()
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --list) printf '%s\n' "${STEPS[@]}"; exit 0 ;;
    *) [[ -n "${CMD[$a]+x}" ]] || { echo "unknown step: $a (see --list)" >&2; exit 1; }; SEL+=("$a") ;;
  esac
done
(( ${#SEL[@]} )) || SEL=("${STEPS[@]}")

LOG="$OUT/logs/run_all_$(date +%Y%m%d_%H%M%S)"
(( DRY )) || mkdir -p "$LOG"
fail=0; i=0
for st in "${SEL[@]}"; do
  i=$((i + 1))
  place="$PLACE"; [[ "$st" == figures ]] && place=""             # no simulation
  cmd="$PY ${CMD[$st]} $place"                                   # printed; PY may hold spaces, the rest may not
  if (( DRY )); then echo "$cmd"; continue; fi
  f=$(printf '%s/%02d_%s.log' "$LOG" "$i" "$st")
  echo "[$(date +%H:%M:%S)] $st: $cmd"
  t0=$SECONDS
  "$PY" ${CMD[$st]} $place > "$f" 2>&1; rc=$?
  printf '%-12s exit %d  %5ds  %s\n' "$st" "$rc" "$((SECONDS - t0))" "$cmd" >> "$LOG/summary.txt"
  (( rc )) && { fail=1; echo "  FAILED (exit $rc): see $f"; }
done
(( DRY )) || { echo "summary: $LOG/summary.txt"; cat "$LOG/summary.txt"; }
exit $fail
