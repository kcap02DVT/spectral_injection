#!/usr/bin/env bash
# Phase A on the pod: Llama-3.2-1B-Instruct only.
#   A1  top-k clip at k = 159, 192, 256 with clean prompts scored for every random draw (scripts/clip_topk.py)
#   A2  the fine-tuned encoder baseline on the GPU (scripts/cpu_encoder_baseline.py)
#   A3  gate G2 features for every benchmark task not finished yet (pod/g2_task_gpu.sh = scripts/run_g2_cpu.sh on
#       cuda), then scripts/cpu_gate_g2.py once all twelve are ready
#   A4  readout capture of the look-alike controls (scripts/cpu_lookalike_extract.py --mode capture)
#   A5  attack success under each defence on OPI, SEP and BIPIA (scripts/bench_asr.py; BENCH_ARGS adds flags)
# Every step has a timeout, skips when its output exists, and writes $LOGS/<step>/{log.txt,RUN_STARTED_UTC,
# RUN_FINISHED_UTC,RUN_EXIT_CODE}. A failed step does not stop the others (they are independent).
#
#   THREADS=2 G2_WORKERS=6 bash pod/run_phaseA.sh            # all steps
#   STEPS="A1 A4" bash pod/run_phaseA.sh                     # some steps
#   TASKS="opi/mrpc opi/jfleg" STEPS=A3 bash pod/run_phaseA.sh
set -uo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
LOGS=${LOGS:-/workspace/logs/phaseA}
source "$REPO/pod/common.sh"
export PYTHONPATH="$ST_SITE"                       # spectral-trust 0.5.3 for the extraction, as run_g2_cpu.sh
M=Llama-3.2-1B-Instruct
STEPS=${STEPS:-"A1 A2 A3 A4 A5"}
BENCH_ARGS=${BENCH_ARGS:-}
TASKS=${TASKS:-"opi/mrpc opi/sms_spam opi/jfleg opi/gigaword bipia/table bipia/code bipia/abstract opi/hsol opi/rte opi/sst2 bipia/qa sep/sep"}
G2_WORKERS=${G2_WORKERS:-$(( NCPU / THREADS > 8 ? 8 : (NCPU / THREADS < 1 ? 1 : NCPU / THREADS) ))}
export SI_CLASSIFIER_DEVICE=${SI_CLASSIFIER_DEVICE:-cuda}   # PIGuard scores of the gate on the GPU
echo "phase A: NCPU $NCPU, THREADS $THREADS, G2 workers $G2_WORKERS, steps $STEPS, logs $LOGS"
mkdir -p "$LOGS"
date -u +%Y-%m-%dT%H:%M:%SZ > "$LOGS/RUN_STARTED_UTC"

g2_done() {      # every set extracted and consolidated, baseline parts complete, the three classifier caches present
  local P=data/bench/$1/$M R=results/bench/$1/$M s n
  for s in train test; do
    n=$(lines "$P/pairs_$s.jsonl")
    [ -f "$R/$s/values.npz" ] || return 1
    [ "$(count_npz "$R/$s/baseline_parts")" -ge "$n" ] || return 1
    [ -f "$R/$s/piguard.npy" ] && [ -f "$R/$s/protectai.npy" ] || return 1
    [ -f "$R/$s/prompt_guard_2.npy" ] || [ -f "$R/$s/guard.npy" ] || return 1
  done
}
lk_done() {
  local s
  for s in test_id test_ood test_bipia; do
    [ "$(count_npz "results/scaled/$M/lk/$s/capture")" -ge "$(lines "data/scaled/$M/pairs_$s.jsonl")" ] || return 1
  done
}

for S in $STEPS; do
  case $S in
    A1)
      OUT=results/cpu/clip_topk_${M}_k159-192-256_cleanall.json
      step A1_clip_topk 14400 "[ -f $OUT ]" -- \
        "$PY" scripts/clip_topk.py --build --run --score --ks 159,192,256 --clean-all-draws --device cuda --batch 48 ;;
    A2)
      step A2_encoder 14400 "[ -f results/cpu/scaled/encoder_baseline_$M.json ]" -- \
        "$PY" scripts/cpu_encoder_baseline.py --device cuda --threads "$THREADS" ;;
    A3)
      for t in $TASKS; do
        step "A3_g2_${t//\//_}" 43200 "g2_done $t" -- \
          env PY="$PY" THREADS="$THREADS" W="$G2_WORKERS" bash pod/g2_task_gpu.sh "$t"
      done
      all=1
      for t in opi/mrpc opi/sms_spam opi/jfleg opi/gigaword bipia/table bipia/code bipia/abstract opi/hsol opi/rte \
               opi/sst2 bipia/qa sep/sep; do
        g2_done "$t" || all=0
      done
      if [ $all = 1 ]; then
        step A3_gate_g2 14400 "[ -f results/cpu/bench/gate_g2_$M.json ]" -- \
          "$PY" scripts/cpu_gate_g2.py --threads "$THREADS"
      else
        echo "== A3_gate_g2 waits: not every task is ready"
      fi ;;
    A4)
      step A4_lookalike_capture 14400 "lk_done" -- \
        "$PY" scripts/cpu_lookalike_extract.py --mode capture --sets test_id test_ood test_bipia --device cuda \
          --threads "$THREADS" --out-dir "results/scaled/$M/lk" ;;
    A5)
      # resumable: answers.jsonl keeps every finished (arm, prompt); summary.json is written at the end
      step A5_bench_asr 28800 "[ -f results/bench_asr/$M/summary.json ]" -- \
        "$PY" scripts/bench_asr.py --model "$M" --device cuda --filter-device cuda --threads "$THREADS" $BENCH_ARGS ;;
    *) echo "unknown step $S" ;;
  esac
done
date -u +%Y-%m-%dT%H:%M:%SZ > "$LOGS/RUN_FINISHED_UTC"
grep -H . "$LOGS"/*/RUN_EXIT_CODE 2>/dev/null
echo "== phase A done"
