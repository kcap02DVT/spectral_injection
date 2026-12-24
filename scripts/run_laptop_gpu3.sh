#!/usr/bin/env bash
# Third part of the laptop queue (ICML2027_PLAN.md, second amendment of 22 December 2026): extraction of the template
# test sets and of the NotInject prompts on Llama-3.2-1B-Instruct (head outputs, no spectral measures), then TT1, TT2 and
# N1 on CPU (scripts/tell_transfer.py --score). Starts when queue 2 has written its last line, if WAIT_FOR is set.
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
[ -n "${WAIT_FOR:-}" ] && until grep -q "queue 2 done" "$WAIT_FOR" 2>/dev/null; do sleep 60; done

job() {
  local name=$1 done_test=$2; shift 2; [ "$1" = "--" ] && shift
  if eval "$done_test"; then echo "== $name: output exists, skipped"; return 0; fi
  echo "== $name started $(date +%H:%M:%S)"
  "$@" >> "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "== $name exit $rc $(date +%H:%M:%S)"
  return $rc
}
ext() {   # ext NAME SET
  job "extract_$1_$2" "[ -f $R/$1/$2/extra.npz ]" -- bash -c "
    $PY scripts/cpu_scale_extract.py --model $M1 --pairs-dir $D/$1 --out-dir $R/$1 --set $2 --heads --no-spectral \
      --device cuda --threads $T &&
    $PY scripts/cpu_scale_extract.py --model $M1 --pairs-dir $D/$1 --out-dir $R/$1 --set $2 --consolidate"
}
for s in test_id test_ood test_bipia; do ext template2 $s; done
ext notinject notinject
job tell_transfer "[ -f results/cpu/scaled/tell_transfer_$M1.json ]" -- $PY scripts/tell_transfer.py --score --threads "$T"
echo "== queue 3 done $(date +%H:%M:%S)"
