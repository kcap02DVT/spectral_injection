#!/usr/bin/env bash
# Gate G2 features for the benchmark tasks named as arguments (bench/task), one after another: extraction with the
# per-head spectral measures at the first SPECTRAL_HEADS heads of the email attribution ranking, consolidation, the
# baseline pass (no Rennervate features), then the off-the-shelf classifier scores. Every step resumes where it
# stopped. Run several lanes in parallel on disjoint tasks, then scripts/cpu_gate_g2.py once every task is ready.
#
#   PY=python THREADS=4 bash scripts/run_g2_cpu.sh sep/sep opi/sst2 bipia/table
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
THREADS=${THREADS:-4}
K=${SPECTRAL_HEADS:-64}
MODEL=Llama-3.2-1B-Instruct
export SI_DATE_STRING="26 Jul 2024" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
# spectral-trust 0.5.3, the pinned version, unpacked as for run_scaled_cpu.sh:
#   pip download spectral-trust==0.5.3 --no-deps -d wheel && python -m zipfile -e wheel/*.whl site
ST_SITE=${ST_SITE:-../spectral-trust-053/site}
export PYTHONPATH="$(cd "$ST_SITE" && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
[ -f "results/cpu/scaled/attribution_heads_$MODEL.json" ] || { echo "no email attribution ranking yet"; exit 1; }
for task in "$@"; do
  P=data/bench/$task/$MODEL
  R=results/bench/$task/$MODEL
  mkdir -p "$R"
  [ -f "$R/tau.npz" ] || cp "results/scaled/$MODEL/tau.npz" "$R/tau.npz"      # the clip is not a gate detector
  for s in train test; do
    if [ ! -f "$R/$s/values.npz" ]; then
      $PY scripts/cpu_scale_extract.py --pairs-dir "$P" --out-dir "$R" --set $s --spectral-heads "$K" \
        --threads "$THREADS" || exit 1
      $PY scripts/cpu_scale_extract.py --pairs-dir "$P" --out-dir "$R" --set $s --consolidate || exit 1
    fi
    n=$(wc -l < "$P/pairs_$s.jsonl")
    if [ "$(ls "$R/$s/baseline_parts" 2>/dev/null | grep -c '\.npz$')" -lt "$n" ]; then
      $PY scripts/cpu_baseline_pass.py --pairs-dir "$P" --out "$R" --set $s --rennervate-pairs 0 \
        --threads "$THREADS" || exit 1
    fi
  done
  $PY scripts/cpu_gate_g2.py --classifiers-only --tasks "$task" --threads "$THREADS" || exit 1
  echo "== $task ready $(date +%H:%M)"
done
echo "== lane done $(date +%H:%M)"
