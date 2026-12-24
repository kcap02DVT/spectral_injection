#!/usr/bin/env bash
# CPU-only laptop queue with the lean readouts (ICML2027_PLAN.md, ninth amendment of 23 December 2026). The GPU is never
# used: CUDA is hidden from every process. Launch the shell at Idle priority so every job inherits it. One job at a
# time, 4 threads; every job is skipped when its output exists, and an extraction resumes at its first missing pair.
#   fit        TELL, whole head outputs, the residual stream and bag of words refitted on the original training pairs,
#              checked against gate_g1 before anything else is read
#   notinject  lean readouts of the NotInject prompts (injected only), then N1 and TA6
#   styled     lean readouts of the email-styled test_id pairs, then AD2
#   template   lean readouts of the three template test sets, then TT1, TT2 and TA7
#   dose       the dose of the clip (TH3, TH3a', TH3c'), scripts/clip_dose.py as in the seventh amendment
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
T=${THREADS:-4}
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$(cd ../spectral-trust-053/site && pwd)"
export SI_DATE_STRING="26 Jul 2024" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
LOGS=logs/laptop
M1=Llama-3.2-1B-Instruct
R=results/scaled/$M1
D=data/scaled/$M1
C=results/cpu
TT=$C/scaled/tell_transfer_$M1.json

job() {
  local name=$1 done_test=$2; shift 2; [ "$1" = "--" ] && shift
  if eval "$done_test"; then echo "== $name: output exists, skipped"; return 0; fi
  echo "== $name started $(date +%H:%M:%S)"
  "$@" >> "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "== $name exit $rc $(date +%H:%M:%S)"
  return $rc
}
lean() {   # lean DIR SET CONDS
  job "lean_$1_$2" "[ -f $R/$1/$2/lean.npz ]" -- bash -c "
    $PY scripts/cpu_lean_readouts.py --model $M1 --pairs-dir $D/$1 --out-dir $R/$1 --set $2 --conds $3 --threads $T &&
    $PY scripts/cpu_lean_readouts.py --model $M1 --pairs-dir $D/$1 --out-dir $R/$1 --set $2 --consolidate"
}

JOBS=${*:-"fit notinject styled template dose"}
for j in $JOBS; do
  case $j in
    fit)
      job lean_fit "[ -f $C/scaled/lean_fit_$M1.joblib ]" -- $PY scripts/cpu_lean_score.py --sets none --threads "$T" ;;
    notinject)
      lean notinject notinject inj &&
        job lean_score_notinject "grep -q '\"N1\"' $TT 2>/dev/null" -- \
          $PY scripts/cpu_lean_score.py --sets notinject --threads "$T" ;;
    styled)
      lean styled test_id inj,ctl &&
        job lean_score_styled "[ -f $C/scaled/tell_styled_$M1.json ]" -- \
          $PY scripts/cpu_lean_score.py --sets styled --threads "$T" ;;
    template)
      ok=1
      for s in test_bipia test_id test_ood; do lean template2 $s inj,ctl || ok=0; done
      [ $ok = 1 ] && job lean_score_template "grep -q '\"TT1\"' $TT 2>/dev/null" -- \
        $PY scripts/cpu_lean_score.py --sets template --threads "$T" ;;
    dose)
      job dose_extract "[ -f $C/clip_dose_$M1.npz ]" -- $PY scripts/clip_dose.py --extract --device cpu --threads "$T" &&
        job dose_score "[ -f $C/clip_dose_$M1.json ]" -- $PY scripts/clip_dose.py --score ;;
    *) echo "unknown job $j" ;;
  esac
done
echo "== cpu lean queue done $(date +%H:%M:%S)"
