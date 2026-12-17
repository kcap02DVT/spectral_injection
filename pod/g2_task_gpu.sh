#!/usr/bin/env bash
# One benchmark task of gate G2 for Llama-3.2-1B-Instruct on the GPU: the steps of scripts/run_g2_cpu.sh (extraction
# with the per-head spectral measures at the first SPECTRAL_HEADS heads of the email attribution ranking,
# consolidation, the baseline pass without Rennervate features, the off-the-shelf classifier scores) with
# --device cuda and W parallel workers per set. Every step resumes: finished parts are kept.
#
#   W=6 THREADS=2 bash pod/g2_task_gpu.sh opi/sst2          (called by pod/run_phaseA.sh; PY and PYTHONPATH set there)
task=$1
PY=${PY:-python}
THREADS=${THREADS:-2}
W=${W:-4}
K=${SPECTRAL_HEADS:-64}
M=Llama-3.2-1B-Instruct
P=data/bench/$task/$M
R=results/bench/$task/$M
[ -f "results/cpu/scaled/attribution_heads_$M.json" ] || { echo "no email attribution ranking"; exit 1; }
mkdir -p "$R"
[ -f "$R/tau.npz" ] || cp "results/scaled/$M/tau.npz" "$R/tau.npz"      # the clip is not a gate detector
for s in train test; do
  n=$(wc -l < "$P/pairs_$s.jsonl")
  if [ ! -f "$R/$s/values.npz" ]; then
    echo "-- $task $s extraction, $n pairs, $W workers $(date -u +%H:%M:%S)"
    bash pod/workers.sh "$n" "$W" "$PY" scripts/cpu_scale_extract.py --pairs-dir "$P" --out-dir "$R" --set "$s" \
      --spectral-heads "$K" --threads "$THREADS" --device cuda || exit 1
    "$PY" scripts/cpu_scale_extract.py --pairs-dir "$P" --out-dir "$R" --set "$s" --consolidate || exit 1
  fi
  if [ "$(ls "$R/$s/baseline_parts" 2>/dev/null | grep -c '\.npz$')" -lt "$n" ]; then
    echo "-- $task $s baseline pass $(date -u +%H:%M:%S)"
    bash pod/workers.sh "$n" "$W" "$PY" scripts/cpu_baseline_pass.py --pairs-dir "$P" --out "$R" --set "$s" \
      --rennervate-pairs 0 --threads "$THREADS" --device cuda || exit 1
  fi
done
echo "-- $task classifiers $(date -u +%H:%M:%S)"
"$PY" scripts/cpu_gate_g2.py --classifiers-only --tasks "$task" --threads "$THREADS" || exit 1
echo "== $task ready $(date -u +%H:%M:%S)"
