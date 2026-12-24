#!/usr/bin/env bash
# W parallel workers of a resumable per-pair script over the index range [0, N): worker k gets
# --start N*k/W --stop N*(k+1)/W. Exit code: the last failing worker's, else 0.
#
#   bash pod/workers.sh N W python scripts/cpu_scale_extract.py --set train ...
n=$1 w=$2
shift 2
pids=()
rc=0
trap 'kill "${pids[@]}" 2>/dev/null; exit 143' TERM INT
for ((k = 0; k < w; k++)); do
  lo=$(( n * k / w )); hi=$(( n * (k + 1) / w ))
  [ "$hi" -gt "$lo" ] || continue
  "$@" --start "$lo" --stop "$hi" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
exit $rc
