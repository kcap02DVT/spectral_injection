#!/usr/bin/env bash
# CPU-only laptop queue (ICML2027_PLAN.md, seventh amendment of 23 December 2026). The GPU is never used: CUDA is hidden
# from every process. Launch the shell at Idle priority so every job inherits it. One job at a time, 4 threads; every
# job is skipped when its output exists, and an extraction resumes at its first missing pair.
#   1. TELL and its comparators on Qwen2.5-1.5B-Instruct from the stored head outputs (reproduction of 19 December)
#   2. the template test sets and the NotInject prompts (TT1, TT2, N1, TA6, TA7)
#   3. the email-styled test_id pairs (AD2)
#   4. the dose of the clip (TH3, TH3a', TH3c')
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
T=${THREADS:-4}
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$(cd ../spectral-trust-053/site && pwd)"
export SI_DATE_STRING="26 Jul 2024" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T
LOGS=logs/laptop
M1=Llama-3.2-1B-Instruct
R=results/scaled/$M1
D=data/scaled/$M1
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
ext() {   # ext NAME SET
  job "cpu_extract_$1_$2" "[ -f $R/$1/$2/extra.npz ]" -- bash -c "
    $PY scripts/cpu_scale_extract.py --model $M1 --pairs-dir $D/$1 --out-dir $R/$1 --set $2 --heads --no-spectral \
      --device cpu --threads $T &&
    $PY scripts/cpu_scale_extract.py --model $M1 --pairs-dir $D/$1 --out-dir $R/$1 --set $2 --consolidate"
}

JOBS=${*:-"gate_qwen15 template notinject styled dose"}
for j in $JOBS; do
  case $j in
    gate_qwen15)
      job gate_qwen15 "[ -f $C/scaled/values_gate_Qwen2.5-1.5B-Instruct_laptop.json ]" -- \
        $PY scripts/cpu_values_gate.py --model Qwen2.5-1.5B-Instruct --threads "$T" --tag _laptop ;;
    template)
      for s in test_id test_ood test_bipia; do ext template2 $s; done ;;
    notinject)
      ext notinject notinject
      [ -f "$R/template2/test_bipia/extra.npz" ] && \
        job tell_transfer "[ -f $C/scaled/tell_transfer_$M1.json ]" -- $PY scripts/tell_transfer.py --score --threads "$T" ;;
    styled)
      ext styled test_id && \
        job tell_styled "[ -f $C/scaled/tell_styled_$M1.json ]" -- $PY scripts/tell_styled.py --score --threads "$T" ;;
    dose)
      job dose_extract "[ -f $C/clip_dose_$M1.npz ]" -- $PY scripts/clip_dose.py --extract --device cpu --threads "$T" &&
        job dose_score "[ -f $C/clip_dose_$M1.json ]" -- $PY scripts/clip_dose.py --score ;;
    *) echo "unknown job $j" ;;
  esac
done
echo "== cpu queue done $(date +%H:%M:%S)"
