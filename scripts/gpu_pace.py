"""Keep the laptop GPU off sustained full load: duty-cycle the queue's GPU jobs and back off when the GPU runs hot.

Every python process whose command line contains --device cuda (or one of --match) is resumed for ON seconds and
suspended for OFF seconds, in turn. OFF grows by half a second per check while the GPU is at or above WARM degrees
(up to MAX_OFF) and shrinks back toward its base below it. At or above HOT degrees every job stays suspended until the
GPU is back at COOL. A process is never left suspended on a clean exit: creating the stop file (default
logs/laptop/gpu_pace.stop) or Ctrl-C resumes every job and exits. Do not force-kill it (taskkill /F skips the resume and
leaves jobs suspended); if that happens, run it again and stop it with the stop file. One line per minute to the log.

    python scripts/gpu_pace.py [--on 3 --off 2 --warm 75 --hot 82 --cool 70] [--log logs/laptop/gpu_pace.log]
"""
import argparse
import atexit
import signal
import subprocess
import sys
import time

import psutil


def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        t, p, u = (x.strip() for x in out.strip().split(","))
        return float(t), float(p), float(u)
    except Exception:
        return None, None, None


def jobs(match):
    out = []
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            if (p.info["name"] or "").lower().startswith("python") and p.pid != psutil.Process().pid:
                cmd = " ".join(p.info["cmdline"] or [])
                if "--device cuda" in cmd or any(m in cmd for m in match):
                    out.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--on", type=float, default=3.0)
    ap.add_argument("--off", type=float, default=2.0)
    ap.add_argument("--max-off", type=float, default=12.0)
    ap.add_argument("--warm", type=float, default=75)
    ap.add_argument("--hot", type=float, default=82)
    ap.add_argument("--cool", type=float, default=70)
    ap.add_argument("--match", nargs="*", default=[])
    ap.add_argument("--log", default="logs/laptop/gpu_pace.log")
    ap.add_argument("--stop-file", default="logs/laptop/gpu_pace.stop")
    a = ap.parse_args()
    log = open(a.log, "a", buffering=1, encoding="utf-8")
    held = {}

    def resume_all():
        for p in list(held.values()):
            try:
                p.resume()
            except psutil.Error:
                pass
        held.clear()

    atexit.register(resume_all)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    off, last_log, hot = a.off, 0.0, False
    import os
    if os.path.exists(a.stop_file):
        os.remove(a.stop_file)
    while True:
        if os.path.exists(a.stop_file):
            resume_all()
            for p in jobs(a.match):             # also any job a previous, force-killed pacer left suspended
                try:
                    p.resume()
                except psutil.Error:
                    pass
            log.write(f"{time.strftime('%H:%M:%S')} stop file: every job resumed, exiting\n")
            return
        t, pw, u = gpu()
        if t is not None:
            if hot and t <= a.cool:
                hot = False
            elif t >= a.hot:
                hot = True
            off = min(a.max_off, off + 0.5) if t >= a.warm else max(a.off, off - 0.25)
        ps = jobs(a.match)
        if not held:                             # first pass, or after a force-killed pacer: start from running
            for p in ps:
                try:
                    p.resume()
                except psutil.Error:
                    pass
        if time.time() - last_log >= 60:
            log.write(f"{time.strftime('%H:%M:%S')} temp={t} power={pw} util={u} jobs={[p.pid for p in ps]} "
                      f"off={off:.1f} hot={hot}\n")
            last_log = time.time()
        if not ps:
            time.sleep(5)
            continue
        if not hot:
            resume_all()
            time.sleep(a.on)
        for p in ps:
            try:
                p.suspend()
                held[p.pid] = p
            except psutil.Error:
                pass
        time.sleep(off if not hot else 5)


if __name__ == "__main__":
    main()
