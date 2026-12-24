#!/usr/bin/env bash
# The registered runs of the two amendments of 22 December 2026 (ICML2027_PLAN.md) on one 16 GB laptop GPU, one job at
# a time. Every job skips when its output exists and writes logs/laptop/<job>.log; a failed job is reported and the
# queue goes on with the jobs that do not need its output. THREADS (default 4) caps the CPU threads of each job so
# that the machine stays usable.
#
#   bash scripts/run_laptop_gpu.sh [job ...]      # default: every job below, in order
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
T=${THREADS:-4}
export PYTHONPATH="$(cd ../spectral-trust-053/site && pwd)"      # spectral-trust 0.5.3, the pinned version
export SI_DATE_STRING="26 Jul 2024" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T SI_CLASSIFIER_DEVICE=cuda
LOGS=logs/laptop
mkdir -p "$LOGS"
M1=Llama-3.2-1B-Instruct
C=results/cpu

job() {     # job NAME DONE_TEST -- command ...
  local name=$1 done_test=$2; shift 2; [ "$1" = "--" ] && shift
  if eval "$done_test"; then echo "== $name: output exists, skipped"; return 0; fi
  echo "== $name started $(date +%H:%M:%S)"
  "$@" >> "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "== $name exit $rc $(date +%H:%M:%S)"
  return $rc
}
kstar() { $PY -c "import json; print(json.load(open('$C/leash_kstar_$1.json'))['k_star'])"; }
grid_with() { $PY -c "g=[16,32,64,128]; k=$1; print(','.join(map(str, g + ([k] if k not in g else []))))"; }
dtype_of() { [ -f "results/scaled/$1/DTYPE" ] && cat "results/scaled/$1/DTYPE" || echo float32; }

extract_small() {   # extract_small SHORT: thresholds, each set without the spectral measures, capture analysis
  local m=$1 dt s t
  if [ ! -f "results/scaled/$m/tau.npz" ]; then
    mkdir -p "results/scaled/$m"
    job "tau_$m" false -- $PY scripts/cpu_scale_extract.py --model "$m" --thresholds --device cuda --dtype float32 \
      --threads "$T"
    if [ ! -f "results/scaled/$m/tau.npz" ]; then
      grep -q "out of memory" "$LOGS/tau_$m.log" || return 1
      echo "== $m does not fit in float32: bfloat16, as registered"
      echo bfloat16 > "results/scaled/$m/DTYPE"
      job "tau_${m}_bf16" false -- $PY scripts/cpu_scale_extract.py --model "$m" --thresholds --device cuda \
        --dtype bfloat16 --threads "$T" || return 1
    else
      echo float32 > "results/scaled/$m/DTYPE"
    fi
  fi
  dt=$(dtype_of "$m")
  for s in train test_id test_ood test_bipia; do
    job "extract_${m}_$s" "[ -f results/scaled/$m/$s/extra.npz ]" -- bash -c "
      $PY scripts/cpu_scale_extract.py --model '$m' --set $s --device cuda --dtype $dt --no-spectral --heads --threads $T &&
      $PY scripts/cpu_scale_extract.py --model '$m' --set $s --consolidate" || return 1
    job "analyse_${m}_$s" "[ -f results/scaled/$m/$s/cells.csv ]" -- \
      $PY -m spectral_injection.specificity_cli --analyse-only "results/scaled/$m/$s"
  done
  for t in test_id test_ood test_bipia; do
    job "capture_${m}_$t" "[ -f $C/scaled/capture_heads_${m}_$t.json ]" -- \
      $PY scripts/cpu_capture_heads.py --model "$m" --root results/scaled --test-split "$t" --tag "_$t" --out $C/scaled
  done
}
leash_small() {     # leash_small HF_ID SHORT: k* on training prompts, then run 6 at k*
  local hf=$1 m=$2 dt
  dt=$(dtype_of "$m")
  [ -f "$C/scaled/capture_heads_${m}_test_id.json" ] || { echo "== leash $m needs its capture heads"; return 1; }
  job "kstar_$m" "[ -f $C/leash_kstar_$m.json ]" -- \
    $PY scripts/leash_kstar.py --model "$hf" --build --run --score --device cuda --dtype "$dt" || return 1
  job "run6_$m" "[ -f results/bench_asr/$m/summary.json ]" -- \
    $PY scripts/bench_asr.py --model "$hf" --device cuda --dtype "$dt" --threads "$T" --ks "$(grid_with "$(kstar "$m")")" \
      --draws 5 --arms none,leash,rand,capture,instaboost,sandwich,spotlight,instructional,filter --filter-device cuda
}

JOBS=${*:-"q56 qwen15_extract kstar_1b qwen15_leash llama3b_extract run6_1b llama3b_leash encoder run4"}
for j in $JOBS; do
  case $j in
    q56)            # run 1 (Q5, Q6): the registered command; the run resumes at the first prompt without answers
      job q56 "[ -f $C/clip_topk_${M1}_k159-192-256_cleanall.json ]" -- \
        $PY scripts/clip_topk.py --run --score --ks 159,192,256 --clean-all-draws --device cuda ;;
    kstar_1b)
      job kstar_1b "[ -f $C/leash_kstar_$M1.json ]" -- \
        $PY scripts/leash_kstar.py --build --run --score --device cuda ;;
    run6_1b)
      [ -f "$C/leash_kstar_$M1.json" ] || { echo "== run6_1b needs k*"; continue; }
      job run6_1b "[ -f results/bench_asr/$M1/summary.json ]" -- \
        $PY scripts/bench_asr.py --device cuda --threads "$T" --ks "$(grid_with "$(kstar $M1)")" --draws 5 \
          --arms none,leash,rand,capture,instaboost,sandwich,spotlight,instructional,filter --filter-device cuda ;;
    encoder)
      job encoder "[ -f $C/scaled/encoder_baseline_$M1.json ]" -- $PY scripts/cpu_encoder_baseline.py --device cuda ;;
    run4)
      job run4 "[ -f $C/scaled/run4_done ]" -- bash -c "
        $PY scripts/cpu_lookalike_extract.py --mode capture --sets test_id test_ood test_bipia --device cuda \
          --threads $T --out-dir results/scaled/$M1/lk && touch $C/scaled/run4_done" ;;
    qwen15_extract) extract_small Qwen2.5-1.5B-Instruct ;;
    qwen15_leash) leash_small Qwen/Qwen2.5-1.5B-Instruct Qwen2.5-1.5B-Instruct ;;
    llama3b_extract)
      [ -f data/scaled/Llama-3.2-3B-Instruct/summary.json ] || { echo "== llama3b_extract needs its pairs"; continue; }
      extract_small Llama-3.2-3B-Instruct ;;
    llama3b_leash) leash_small meta-llama/Llama-3.2-3B-Instruct Llama-3.2-3B-Instruct ;;
    *) echo "unknown job $j" ;;
  esac
done
echo "== queue done $(date +%H:%M:%S)"
