#!/usr/bin/env bash
# Second part of the laptop queue (ICML2027_PLAN.md, second amendment of 22 December 2026): the dose account (TH3) and
# run 9 on Llama-3.2-1B-Instruct. Same conventions as scripts/run_laptop_gpu.sh, which must have produced run 1 and k*.
#
#   bash scripts/run_laptop_gpu2.sh [job ...]
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
T=${THREADS:-4}
export SI_DATE_STRING="26 Jul 2024" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T
LOGS=logs/laptop
mkdir -p "$LOGS"
M1=Llama-3.2-1B-Instruct
C=results/cpu

job() {
  local name=$1 done_test=$2; shift 2; [ "$1" = "--" ] && shift
  if eval "$done_test"; then echo "== $name: output exists, skipped"; return 0; fi
  echo "== $name started $(date +%H:%M:%S)"
  "$@" >> "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "== $name exit $rc $(date +%H:%M:%S)"
  return $rc
}

for j in ${*:-"dose adaptive"}; do
  case $j in
    dose)
      job dose_extract "[ -f $C/clip_dose_$M1.npz ]" -- $PY scripts/clip_dose.py --extract --device cuda --threads "$T"
      [ -f "$C/clip_topk_${M1}_k159-192-256_cleanall.json" ] && \
        job dose_score "[ -f $C/clip_dose_$M1.json ]" -- $PY scripts/clip_dose.py --score ;;
    adaptive)
      [ -f "$C/leash_kstar_$M1.json" ] || { echo "== adaptive needs k*"; continue; }
      job adaptive "[ -f $C/clip_adaptive_$M1.json ]" -- \
        $PY scripts/clip_adaptive.py --build --run --score --device cuda ;;
    *) echo "unknown job $j" ;;
  esac
done
echo "== queue 2 done $(date +%H:%M:%S)"
