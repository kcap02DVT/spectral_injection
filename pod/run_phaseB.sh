#!/usr/bin/env bash
# Phase B on the pod: the scaled email pipeline and the defence benchmark for other models.
# Per model (MODELS, default Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Qwen2.5-1.5B-Instruct), in order:
#   B01 pairs        scaled pair sets with the model's tokenizer (pod/build_pairs.sh, CPU, N_BUILD chunks)
#   B02 attribution  attribution patching of every head, train + test_id (ranking for the spectral heads)
#   B03 thresholds   clip thresholds tau_h (q = 0.99, 300 clean training prompts)
#   B04 extract      per set, W workers, spectral measures at the first SPECTRAL_HEADS attribution heads, consolidate
#   B05 analyse      cells.csv per set (spectral_injection.specificity_cli --analyse-only)
#   B06 capture      capture heads and per-head specificity for test_id, test_ood, test_bipia
#   B07 attribution  second pass: fills A1 now that the capture heads exist (reads the stored pairs only)
#   B08 heads        values@external head outputs (scripts/cpu_head_outputs.py)
#   B09 baseline     TaskTracker, Attention Tracker and Rennervate passes per set
#   B10 at_heads     Attention Tracker head selection for the model
#   B11 gate         gate G1 classifier caches, then the gate
#   B12 bench        scripts/bench_asr.py (LEASH and the comparison defences on OPI, SEP, BIPIA)
# A failed step stops that model's chain (later steps need its output) and the next model starts. Every step has a
# timeout, skips when its output exists, and writes $LOGS/<model>/<step>/{log.txt,RUN_STARTED_UTC,RUN_FINISHED_UTC,
# RUN_EXIT_CODE}.
#
#   bash pod/run_phaseB.sh
#   MODELS="Qwen/Qwen2.5-1.5B-Instruct" SPECTRAL_HEADS=0 bash pod/run_phaseB.sh     # all heads (slow at 7-8B)
#   DTYPE=bfloat16 EXTRACT_WORKERS=4 bash pod/run_phaseB.sh                         # more workers per GPU
#   NO_BENCH="Qwen2.5-7B-Instruct" bash pod/run_phaseB.sh                           # skip B12 for the short names listed
set -uo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
LOGS_ROOT=${LOGS:-/workspace/logs/phaseB}
source "$REPO/pod/common.sh"
export PYTHONPATH="$ST_SITE"                       # spectral-trust 0.5.3 (the attribution step inserts $ST055 first)
export SI_CLASSIFIER_DEVICE=${SI_CLASSIFIER_DEVICE:-cuda}
MODELS=${MODELS:-"meta-llama/Llama-3.1-8B-Instruct Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-1.5B-Instruct"}
SPECTRAL_HEADS=${SPECTRAL_HEADS:-64}
DTYPE=${DTYPE:-float32}
N_BUILD=${N_BUILD:-$(( NCPU > 6 ? 6 : NCPU ))}
BENCH_ARGS=${BENCH_ARGS:-""}
SETS="train test_id test_ood test_bipia"
C=results/cpu/scaled
echo "phase B: models $MODELS | NCPU $NCPU THREADS $THREADS | spectral heads $SPECTRAL_HEADS | dtype $DTYPE"

all_parts() {     # all_parts DIR_SUFFIX: every set of $R has as many npz in <set>/<suffix> as pairs
  local s
  for s in $SETS; do
    [ "$(count_npz "$R/$s/$1")" -ge "$(lines "$D/pairs_$s.jsonl")" ] || return 1
  done
}
ren_done() {
  local n
  n=$(lines "$D/pairs_train.jsonl"); [ "$n" -gt 200 ] && n=200
  [ "$(count_npz "$R/train/rennervate")" -ge "$n" ]
}
a1_done() {
  "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$C/attribution_heads_$short.json'))['A1_hypergeom_p'] is not None else 1)" 2>/dev/null
}

run_model() {
  local hf=$1 s t n
  short=${hf##*/}
  D=data/scaled/$short
  R=results/scaled/$short
  LOGS=$LOGS_ROOT/$short
  mkdir -p "$LOGS"
  case $short in
    *1.5B*|*1B*|*3B*) W=${EXTRACT_WORKERS:-4} ;;
    *) W=${EXTRACT_WORKERS:-2} ;;           # 7-8B in float32: about 32 GB of weights per worker
  esac
  [ $(( W * THREADS )) -le "$NCPU" ] || W=$(( NCPU / THREADS > 0 ? NCPU / THREADS : 1 ))
  echo "== model $hf ($short): $W extraction workers"
  step B01_pairs 21600 "[ -f $D/summary.json ]" -- env N="$N_BUILD" PY="$PY" bash pod/build_pairs.sh "$hf" || return 1
  step B02_attribution 43200 "[ -f $C/attribution_heads_$short.json ]" -- \
    "$PY" scripts/cpu_attribution_heads.py --scaled --model "$hf" --device cuda --threads "$THREADS" --st-src "$ST055" \
    || return 1
  step B03_thresholds 7200 "[ -f $R/tau.npz ]" -- \
    "$PY" scripts/cpu_scale_extract.py --model "$hf" --device cuda --dtype "$DTYPE" --thresholds --threads "$THREADS" \
    || return 1
  for s in $SETS; do
    n=$(lines "$D/pairs_$s.jsonl")
    step "B04_extract_$s" 86400 "[ -f $R/$s/values.npz ]" -- bash -c "
      bash pod/workers.sh $n $W '$PY' scripts/cpu_scale_extract.py --model '$hf' --device cuda --dtype $DTYPE \
        --set $s --spectral-heads $SPECTRAL_HEADS --threads $THREADS &&
      '$PY' scripts/cpu_scale_extract.py --model '$hf' --set $s --consolidate" || return 1
  done
  for s in $SETS; do
    step "B05_analyse_$s" 14400 "[ -f $R/$s/cells.csv ]" -- "$PY" -m spectral_injection.specificity_cli --analyse-only "$R/$s"
    [ -f "$R/$s/cells.csv" ] || return 1          # the figure after cells.csv may fail without stopping the chain
  done
  for t in test_id test_ood test_bipia; do
    step "B06_capture_$t" 3600 "[ -f $C/capture_heads_${short}_$t.json ]" -- \
      "$PY" scripts/cpu_capture_heads.py --model "$short" --root results/scaled --test-split "$t" --tag "_$t" --out "$C" \
      || return 1
    extra=""; [ "$t" = test_bipia ] && extra="--cluster-host"
    step "B06_specificity_$t" 14400 "[ -f $C/specificity_${short}_$t.json ]" -- \
      "$PY" scripts/cpu_specificity.py --model "$short" --root results/scaled --test-split "$t" --tag "_$t" --out "$C" $extra
  done
  step B07_attribution_a1 7200 "a1_done" -- \
    "$PY" scripts/cpu_attribution_heads.py --scaled --model "$hf" --device cuda --threads "$THREADS" --st-src "$ST055"
  step B08_heads 43200 "all_parts heads" -- \
    "$PY" scripts/cpu_head_outputs.py --model "$hf" --device cuda --dtype "$DTYPE" --threads "$THREADS" --sets $SETS \
    || return 1
  for s in $SETS; do
    n=$(lines "$D/pairs_$s.jsonl")
    if [ "$s" = train ]; then done_t="[ \$(count_npz $R/train/baseline_parts) -ge $n ] && ren_done"
    else done_t="[ \$(count_npz $R/$s/baseline_parts) -ge $n ]"; fi
    step "B09_baseline_$s" 43200 "$done_t" -- \
      bash pod/workers.sh "$n" "$W" "$PY" scripts/cpu_baseline_pass.py --model "$hf" --device cuda --dtype "$DTYPE" \
        --set "$s" --threads "$THREADS" || return 1
  done
  step B10_at_heads 3600 "[ -f $C/attention_tracker_heads_$short.json ]" -- \
    "$PY" scripts/cpu_attention_tracker.py --select-only --model "$hf" --device cuda --dtype "$DTYPE" --threads "$THREADS" \
    || return 1
  step B11_gate_classifiers 21600 "false" -- \
    "$PY" scripts/cpu_gate_g1.py --model "$hf" --classifiers-only --threads "$THREADS" || return 1
  step B11_gate 21600 "[ -f $C/gate_g1_$short.json ]" -- \
    "$PY" scripts/cpu_gate_g1.py --model "$hf" --threads "$THREADS" || return 1
  case " ${NO_BENCH:-} " in
    *" $short "*) echo "== B12_bench skipped for $short (NO_BENCH)" ; return 0 ;;
  esac
  step B12_bench 43200 "[ -f results/bench_asr/$short/summary.json ]" -- \
    "$PY" scripts/bench_asr.py --model "$hf" --device cuda --dtype "$DTYPE" --threads "$THREADS" --filter-device cuda \
      $BENCH_ARGS || return 1
}

mkdir -p "$LOGS_ROOT"
date -u +%Y-%m-%dT%H:%M:%SZ > "$LOGS_ROOT/RUN_STARTED_UTC"
for hf in $MODELS; do
  run_model "$hf" || echo "== $hf stopped at a failed step (see $LOGS_ROOT/${hf##*/})"
done
date -u +%Y-%m-%dT%H:%M:%SZ > "$LOGS_ROOT/RUN_FINISHED_UTC"
grep -rH . "$LOGS_ROOT"/*/*/RUN_EXIT_CODE 2>/dev/null
echo "== phase B done"
