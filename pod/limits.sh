#!/usr/bin/env bash
# The pod's real limits (what the container may use, not what the host reports). Run before sizing parallelism.
echo "-- cgroup memory"
if [ -r /sys/fs/cgroup/memory.max ]; then
  m=$(cat /sys/fs/cgroup/memory.max)
  echo "memory.max (v2): $m $( [ "$m" != max ] && echo "($(( m / 1024 / 1024 / 1024 )) GiB)")"
  [ -r /sys/fs/cgroup/memory.current ] && echo "memory.current: $(( $(cat /sys/fs/cgroup/memory.current) / 1024 / 1024 )) MiB"
  [ -r /sys/fs/cgroup/memory.swap.max ] && echo "memory.swap.max: $(cat /sys/fs/cgroup/memory.swap.max)"
elif [ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
  m=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)
  echo "memory.limit_in_bytes (v1): $m ($(( m / 1024 / 1024 / 1024 )) GiB)"
else
  echo "no cgroup memory file found"
fi
free -g 2>/dev/null | head -2
echo "-- cgroup cpu"
if [ -r /sys/fs/cgroup/cpu.max ]; then
  read -r q p < /sys/fs/cgroup/cpu.max
  echo "cpu.max (v2): $q $p $( [ "$q" != max ] && echo "(= $(( (q + p - 1) / p )) CPUs)")"
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
  q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
  echo "cfs quota (v1): $q / $p $( [ "$q" -gt 0 ] && echo "(= $(( (q + p - 1) / p )) CPUs)")"
fi
echo "nproc (host view): $(nproc)"
echo "-- GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu \
  --format=csv 2>/dev/null || echo "nvidia-smi unavailable"
echo "-- disks"
df -h / /workspace 2>/dev/null
echo "-- /dev/shm"
df -h /dev/shm 2>/dev/null
echo "-- HF cache"
du -sh "${HF_HOME:-/root/hf}" 2>/dev/null || true
