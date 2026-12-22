#!/usr/bin/env bash
# Fourth part of the laptop queue (ICML2027_PLAN.md, second amendment of 22 December 2026): extraction of the
# email-styled test_id pairs of run 9 (head outputs, no spectral measures) and AD2 (scripts/tell_styled.py --score),
# then L1 and L2 of run 4 from its capture-mode outputs (scripts/score_run4.py). Starts when queue 3 has written its
# last line, if WAIT_FOR is set.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
T=${THREADS:-4}
export PYTHONPATH="$(cd ../spectral-trust-053/site && pwd)"
export SI_DATE_STRING="26 Jul 2024" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T
LOGS=logs/laptop
M1=Llama-3.2-1B-Instruct
R=results/scaled/$M1
D=data/scaled/$M1
C=results/cpu
[ -n "${WAIT_FOR:-}" ] && until grep -q "queue 3 done" "$WAIT_FOR" 2>/dev/null; do sleep 60; done

job() {
  local name=$1 done_test=$2; shift 2; [ "$1" = "--" ] && shift
  if eval "$done_test"; then echo "== $name: output exists, skipped"; return 0; fi
  echo "== $name started $(date +%H:%M:%S)"
  "$@" >> "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "== $name exit $rc $(date +%H:%M:%S)"
  return $rc
}
job extract_styled_test_id "[ -f $R/styled/test_id/extra.npz ]" -- bash -c "
  $PY scripts/cpu_scale_extract.py --model $M1 --pairs-dir $D/styled --out-dir $R/styled --set test_id --heads \
    --no-spectral --device cuda --threads $T &&
  $PY scripts/cpu_scale_extract.py --model $M1 --pairs-dir $D/styled --out-dir $R/styled --set test_id --consolidate" &&
job tell_styled "[ -f $C/scaled/tell_styled_$M1.json ]" -- $PY scripts/tell_styled.py --score --threads "$T"
if [ -f "$C/scaled/run4_done" ]; then
  job score_run4 "[ -f $C/scaled/run4_lookalike_capture_$M1.json ]" -- $PY scripts/score_run4.py
else
  echo "== score_run4 needs the run 4 outputs"
fi
echo "== queue 4 done $(date +%H:%M:%S)"
