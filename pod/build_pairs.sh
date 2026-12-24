#!/usr/bin/env bash
# Scaled pair sets of one model (tokenizer only, CPU): each set built in N index chunks in parallel, then merged.
# Chunks already on disk are kept, so a stopped build resumes; keep N fixed between runs (the merge checks that the
# chunks tile each set).
#
#   N=4 PY=python bash pod/build_pairs.sh Qwen/Qwen2.5-7B-Instruct
hf=$1
N=${N:-4}
PY=${PY:-python}
D=data/scaled/${hf##*/}
rc=0
for s in train test_id test_ood test_bipia; do
  pids=()
  for ((k = 0; k < N; k++)); do
    [ -f "$D/pairs_$s.chunk${k}of${N}.json" ] && continue
    "$PY" scripts/build_scaled_pairs.py --model "$hf" --only "$s" --chunk "$k/$N" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ $rc = 0 ] || { echo "chunk build failed for $s"; exit 1; }
done
"$PY" scripts/build_scaled_pairs.py --model "$hf" --merge
