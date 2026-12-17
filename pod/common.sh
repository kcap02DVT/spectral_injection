# Sourced by the pod phase scripts: environment and the step runner. Not run on its own.
#
#   step NAME TIMEOUT DONE_TEST -- command ...
#
# runs the command under `timeout` unless DONE_TEST (a shell test, e.g. '[ -f out.json ]') already holds, with its
# own folder $LOGS/NAME holding log.txt, RUN_STARTED_UTC, RUN_FINISHED_UTC and RUN_EXIT_CODE (124 = timed out,
# "skipped" = output already there). Returns the command's exit code.

REPO=${REPO:-/workspace/spectral_injection}
VENV=${VENV:-/workspace/venv}
export HF_HOME=${HF_HOME:-/root/hf}                       # container disk, not the network volume
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}                 # models are downloaded by pod/setup.sh
export SI_DATE_STRING="26 Jul 2024" PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export TOKENIZERS_PARALLELISM=false
ST_SITE=${ST_SITE:-/workspace/spectral-trust-053/site}    # spectral-trust 0.5.3, unpacked wheel (pinned version)
ST055=${ST055:-/workspace/spectral-trust-055/src}         # spectral-trust 0.5.x source tree (Attributor)
PY=${PY:-$VENV/bin/python}

cpu_quota() {
  # CPUs the container may use: cgroup v2 cpu.max, v1 cfs quota, else nproc
  local q p
  if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r q p < /sys/fs/cgroup/cpu.max
    [ "$q" != "max" ] && { echo $(( (q + p - 1) / p )); return; }
  elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    [ "$q" -gt 0 ] && { echo $(( (q + p - 1) / p )); return; }
  fi
  nproc
}
NCPU=${NCPU:-$(cpu_quota)}
THREADS=${THREADS:-2}                                      # per process; workers x THREADS <= NCPU
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS

# the HF token is read from a file, exported for downloads only, never printed
if [ -z "${HF_TOKEN:-}" ] && [ -r /root/.hf_token ]; then
  HF_TOKEN=$(tr -d '[:space:]' < /root/.hf_token); export HF_TOKEN
fi

step() {
  local name=$1 tmo=$2 done_test=$3
  shift 3
  [ "$1" = "--" ] && shift
  local d="$LOGS/$name"
  mkdir -p "$d"
  if eval "$done_test"; then
    echo "skipped" > "$d/RUN_EXIT_CODE"
    echo "== $name: output exists, skipped"
    return 0
  fi
  date -u +%Y-%m-%dT%H:%M:%SZ > "$d/RUN_STARTED_UTC"
  rm -f "$d/RUN_EXIT_CODE" "$d/RUN_FINISHED_UTC"
  echo "== $name started $(cat "$d/RUN_STARTED_UTC") (timeout ${tmo}s, log $d/log.txt)"
  timeout --signal=TERM --kill-after=120 "$tmo" "$@" >> "$d/log.txt" 2>&1
  local rc=$?
  echo "$rc" > "$d/RUN_EXIT_CODE"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$d/RUN_FINISHED_UTC"
  echo "== $name exit $rc at $(cat "$d/RUN_FINISHED_UTC")"
  return $rc
}

count_npz() { ls "$1" 2>/dev/null | grep -c '\.npz$'; }
lines() { wc -l < "$1"; }

cd "$REPO" || { echo "no repo at $REPO"; exit 1; }
[ -x "$PY" ] || { echo "no venv python at $PY: run pod/setup.sh first"; exit 1; }
