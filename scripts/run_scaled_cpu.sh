#!/usr/bin/env bash
# The scaled CPU run of Llama-3.2-1B-Instruct, in order. Registered in ICML2027_PLAN.md ("Registration of the scaled
# pair sets"). Every step resumes: a finished step's outputs are kept and a stopped extraction restarts at the first
# missing pair.
#
#   PY=/path/to/python THREADS=8 bash scripts/run_scaled_cpu.sh [steps...]
#
# Steps: pairs thresholds extract analyse detect attribution readout (default: all, in that order).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
THREADS=${THREADS:-8}
MODEL=Llama-3.2-1B-Instruct
RES=results/scaled/$MODEL
OUT=results/cpu/scaled
export SI_DATE_STRING="26 Jul 2024" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
# The per-head spectral measures need spectral-trust 0.3.0, the version requirements.txt pins:
#   pip download spectral-trust==0.3.0 --no-deps -d wheel && python -m zipfile -e wheel/*.whl site
ST_SITE=${ST_SITE:-../spectral-trust-030/site}
export PYTHONPATH="$(cd "$ST_SITE" && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
STEPS=${*:-pairs thresholds extract analyse detect attribution readout}
SETS="train test_id test_bipia test_ood"
mkdir -p "$OUT"

for step in $STEPS; do
  echo "== $step $(date +%H:%M:%S)"
  case $step in
    pairs)
      if [ ! -f "data/scaled/$MODEL/summary.json" ]; then
        $PY scripts/build_scaled_pairs.py --merge
      fi ;;
    thresholds)
      [ -f "$RES/tau.npz" ] || $PY scripts/cpu_scale_extract.py --thresholds --threads "$THREADS" ;;
    extract)
      for s in $SETS; do
        [ -f "$RES/$s/values.npz" ] && continue
        $PY scripts/cpu_scale_extract.py --set "$s" --threads "$THREADS"
        $PY scripts/cpu_scale_extract.py --set "$s" --consolidate
      done ;;
    analyse)
      for s in $SETS; do
        [ -f "$RES/$s/cells.csv" ] || $PY -m spectral_injection.specificity_cli --analyse-only "$RES/$s"
      done
      for t in test_id test_ood test_bipia; do
        $PY scripts/cpu_capture_heads.py --root results/scaled --test-split "$t" --tag "_$t" --out "$OUT"
        extra=""; [ "$t" = test_bipia ] && extra="--cluster-host"
        $PY scripts/cpu_specificity.py --root results/scaled --test-split "$t" --tag "_$t" --out "$OUT" $extra
      done ;;
    detect)
      [ -f "$RES/test_ood/guard.npy" ] || $PY scripts/cpu_scale_detect.py --guard --threads "$THREADS"
      $PY scripts/cpu_scale_detect.py ;;
    attribution)
      $PY scripts/cpu_attribution_heads.py --scaled --threads "$THREADS" --st-src ../spectral-trust-055/src ;;
    readout)
      $PY scripts/cpu_anchored_readout.py --scaled ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
echo "== done $(date +%H:%M:%S)"
