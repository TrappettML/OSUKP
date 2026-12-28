#!/usr/bin/env bash
# run_all.sh — every script of this experiment at the defaults of its README.
#
# Every parameter is written out below (nothing is left to a script default), so this file is the one place
# to check them.
#
# Usage (from anywhere; it runs in this folder):
#   ./run_all.sh                          every step, in order, on every GPU of the node (JAX kernel)
#   ./run_all.sh coverage                 only these steps, in the order given
#   ./run_all.sh --dry-run                print the commands, run nothing
#   ./run_all.sh --list                   the step names
#   PLACE="--workers 4" ./run_all.sh      CPU workers instead of the GPUs ("" = in-process, e.g. the laptop)
#   BACKEND=numpy PLACE="" ./run_all.sh   the NumPy reference, one seed at a time
#   OUT=/scratch/sscl ./run_all.sh        results somewhere other than results/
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
SEEDS=20; TASKS=40
m=8; s=3

declare -A CMD
STEPS=(coverage coverage_wide)
CMD[coverage]="scripts/run_coverage.py --m $m --s $s --tasks $TASKS --seeds $SEEDS --backend $BACKEND --out $OUT/coverage"
CMD[coverage_wide]="scripts/run_coverage.py --m 16 32 --s $s --tasks $TASKS --seeds $SEEDS --backend $BACKEND --out $OUT/coverage"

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
  cmd="$PY ${CMD[$st]} $PLACE"                                   # printed; PY may hold spaces, the rest may not
  if (( DRY )); then echo "$cmd"; continue; fi
  f=$(printf '%s/%02d_%s.log' "$LOG" "$i" "$st")
  echo "[$(date +%H:%M:%S)] $st: $cmd"
  t0=$SECONDS
  "$PY" ${CMD[$st]} $PLACE > "$f" 2>&1; rc=$?
  printf '%-14s exit %d  %5ds  %s\n' "$st" "$rc" "$((SECONDS - t0))" "$cmd" >> "$LOG/summary.txt"
  (( rc )) && { fail=1; echo "  FAILED (exit $rc): see $f"; }
done
(( DRY )) || { echo "summary: $LOG/summary.txt"; cat "$LOG/summary.txt"; }
exit $fail
