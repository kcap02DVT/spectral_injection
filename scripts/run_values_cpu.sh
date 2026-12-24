#!/usr/bin/env bash
# The values readout on the scaled email sets for one model up to 3B parameters, on CPU, in order. Every step
# resumes: a finished step's outputs are kept and a stopped extraction restarts at the first missing pair.
#
#   MODEL=Qwen2.5-1.5B-Instruct THREADS=8 CHUNKS=4 bash scripts/run_values_cpu.sh [steps...]
#
# Steps: pairs thresholds extract (default, in that order), then gate, which is never run by default: it reads the
# test sets, so it runs only after the model's run is registered in ICML2027_PLAN.md.
#
# One forward pass per prompt: scripts/cpu_scale_extract.py --heads writes, from the same pass, every output of the
# extraction of the Llama-3.2-1B-Instruct run (per-head spectral measures included) and the head outputs of
# scripts/cpu_head_outputs.py, which that run computed in a second pass. Both match the two original scripts bit for
# bit. The step `heads` (the second pass alone) is kept for a set extracted without --heads. SPECTRAL=0 skips the
# per-head spectral measures, which the values readout does not read; it is off by default.
#
# Models: Llama-3.2-1B-Instruct, Llama-3.2-3B-Instruct, Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, Qwen3-1.7B,
# gemma-2-2b-it (weights in the local Hugging Face cache). Not SmolLM3 or Granite 3.3, whose chat template writes
# today's date without a way to pin it.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
THREADS=${THREADS:-8}
CHUNKS=${CHUNKS:-4}
SPECTRAL=${SPECTRAL:-1}
ST_SITE=${ST_SITE:-../spectral-trust-053/site}    # spectral-trust 0.5.3, unpacked wheel (pinned version), as run_g2_cpu.sh
export PYTHONPATH="$(cd "$ST_SITE" && pwd)${PYTHONPATH:+:$PYTHONPATH}"
MODEL=${MODEL:?set MODEL, e.g. MODEL=Qwen2.5-1.5B-Instruct}
HF=$($PY -c "import sys; sys.path.insert(0, 'scripts'); from cpu_scale_extract import hf_id; print(hf_id('$MODEL'))")
PAIRS=data/scaled/$MODEL
RES=results/scaled/$MODEL
export SI_DATE_STRING="26 Jul 2024" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
STEPS=${*:-pairs thresholds extract}
SETS="train test_id test_ood test_bipia"
[ -f data/enronqa/rows_train_sample.json ] || $PY scripts/fetch_enronqa_hosts.py data/enronqa/rows_train_sample.json

for step in $STEPS; do
  echo "== $MODEL $step $(date +%H:%M:%S)"
  case $step in
    pairs)
      if [ ! -f "$PAIRS/summary.json" ]; then
        # tokenizer only; the chunks of a set run in parallel, one thread each
        for s in $SETS; do
          for k in $(seq 0 $((CHUNKS - 1))); do
            [ -f "$PAIRS/pairs_$s.chunk${k}of$CHUNKS.json" ] && continue
            OMP_NUM_THREADS=1 $PY scripts/build_scaled_pairs.py --model "$HF" --only "$s" --chunk "$k/$CHUNKS" &
          done
          wait
        done
        $PY scripts/build_scaled_pairs.py --model "$HF" --merge
      fi ;;
    thresholds)
      [ -f "$RES/tau.npz" ] || $PY scripts/cpu_scale_extract.py --model "$MODEL" --thresholds --threads "$THREADS" ;;
    extract)
      for s in $SETS; do
        [ -f "$RES/$s/extra.npz" ] && continue
        extra=""; [ "$SPECTRAL" = 0 ] && extra="--no-spectral"
        $PY scripts/cpu_scale_extract.py --model "$MODEL" --set "$s" --threads "$THREADS" --heads $extra
        $PY scripts/cpu_scale_extract.py --model "$MODEL" --set "$s" --consolidate
      done ;;
    heads)
      $PY scripts/cpu_head_outputs.py --model "$MODEL" --sets $SETS --threads "$THREADS" ;;
    gate)
      $PY scripts/cpu_values_gate.py --model "$MODEL" --threads "$THREADS" ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
echo "== done $(date +%H:%M:%S)"
