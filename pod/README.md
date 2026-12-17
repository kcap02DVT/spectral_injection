# Pod runs (one A100 80GB)

Everything here runs from the repository root on the pod. Phase A finishes the Llama-3.2-1B-Instruct work; phase B
runs the scaled email pipeline and the defence benchmark on Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct and
Qwen2.5-1.5B-Instruct. Every step has a timeout, skips when its output already exists, writes its own log and a
`RUN_STARTED_UTC` / `RUN_FINISHED_UTC` / `RUN_EXIT_CODE` file under `/workspace/logs/<phase>/...`, and resumes where
it stopped when relaunched (per-pair outputs are written atomically).

## Files

| file | what it does |
|---|---|
| `setup.sh` | venv without system site packages, torch from the CUDA wheel index matching the driver, pinned `requirements.txt`, spectral-trust 0.5.3, model download to `$HF_HOME` (container disk), versions, dry run (1B load, one GPU forward, one write and read back) |
| `limits.sh` | cgroup `memory.max` and `cpu.max`, nvidia-smi memory, `df` of `/` and `/workspace`, `/dev/shm` |
| `common.sh` | sourced by the phase scripts: environment (threads, `HF_HOME`, offline hub, token from `/root/.hf_token`, never printed) and the `step` runner |
| `workers.sh` | W parallel workers of a resumable per-pair script (`--start/--stop` ranges) |
| `g2_task_gpu.sh` | one benchmark task of gate G2: the steps of `scripts/run_g2_cpu.sh` on cuda with W workers |
| `build_pairs.sh` | one model's scaled pair sets, N chunks per set in parallel, then the merge |
| `run_phaseA.sh` | A1 top-k clip at k = 159, 192, 256 (clean prompts for every draw), A2 encoder baseline on cuda, A3 the G2 benchmark tasks not finished yet then `cpu_gate_g2.py`, A4 look-alike capture, A5 `bench_asr.py` on the 1B |
| `run_phaseB.sh` | per model: pairs, attribution, thresholds, extraction, analysis, capture heads, head outputs, baseline passes, Attention Tracker heads, gate G1, `bench_asr.py` |

## Order within an 18-hour budget

The registered runs are cut to fit 18 A100 hours (amendment of 17 December 2026 in ICML2027_PLAN.md). Run in this
order and stop at the budget. The extras are added only if hours remain, in the order listed.

1. `bash pod/limits.sh`, `bash pod/setup.sh`, the launch sheet, and the measured time of one unit of every step (1 h).
2. `MODELS="meta-llama/Llama-3.1-8B-Instruct" bash pod/run_phaseB.sh`: the full pipeline and the benchmark (about 9 h).
3. `STEPS="A1 A2 A4" bash pod/run_phaseA.sh`: LEASH at 159, 192 and 256 heads, the encoder, look-alike capture (about 2 h).
4. `MODELS="Qwen/Qwen2.5-7B-Instruct" NO_BENCH="Qwen2.5-7B-Instruct" bash pod/run_phaseB.sh`: capture and detection
   without the benchmark (about 5 h).
5. Extras, if hours remain: `STEPS=A5 BENCH_ARGS="--draws 3" bash pod/run_phaseA.sh` (the 1B benchmark), then the
   Qwen2.5-7B benchmark with `BENCH_ARGS="--draws 3 --instaboost-beta 1"`.

A3 (the 1B benchmark-gate extractions) stays on the laptop lanes. Qwen2.5-1.5B is not run.

## Launch order

1. On the laptop, pack the repository with its data and the inputs phase A reads (no `rsync` here: `tar` then upload):
   - the repo (scripts, `spectral_injection/`, `pod/`), `data/` including the git-ignored `data/enronqa/`;
   - `results/cpu/*.json`, `results/cpu/scaled/*.json`, `results/scaled/Llama-3.2-1B-Instruct/tau.npz` and the folder
     tree of `results/scaled/Llama-3.2-1B-Instruct/` (the encoder writes `encoder_ft.npy` into each set's folder),
     `results/scaled/Llama-3.2-1B-Instruct/lk/`, and `results/bench/` (the G2 parts already extracted on CPU, so A3
     resumes them instead of redoing them);
   - `../spectral-trust-053/site` to `/workspace/spectral-trust-053/site` (else `setup.sh` fetches the pinned wheel)
     and `../spectral-trust-055/src` to `/workspace/spectral-trust-055/src` (the attribution step needs its `Attributor`;
     it is a local source tree, not on PyPI).
2. On the pod, put the Hugging Face token (read access to the gated meta-llama repos) in `/root/.hf_token`, mode 600,
   by hand. It is read by `setup.sh` and `common.sh`, exported only for downloads, never echoed or written elsewhere.
3. `bash pod/limits.sh`, and fill the launch sheet below.
4. `bash pod/setup.sh` (about 15 min: torch, requirements, about 40 GB of models; the dry run prints peak GPU memory).
5. In tmux: `bash pod/run_phaseA.sh`. A1, A2, A4 and A5 take minutes to an hour each; A3 is CPU-bound (spectral
   measures) and takes most of the phase.
6. In tmux: `bash pod/run_phaseB.sh` after phase A, or alongside phase A's A3 only if the GPU memory budget below
   allows it (A3 uses about 6 GB per worker; a 7-8B extraction about 36 GB per worker in float32).
7. Before stopping the pod: copy `results/` and `/workspace/logs/` back, check every `RUN_EXIT_CODE` is 0 or `skipped`,
   delete `/root/.hf_token`, and revoke the token if it was created for this pod.

Notes
- The 1B defaults reproduce the stored results and file names. New options write new files: `clip_topk.py` tags its
  outputs (`_k159-192-256_cleanall`), new models go to `data/scaled/<short>/`, `results/scaled/<short>/`,
  `results/cpu/scaled/*_<short>*.json`, `results/bench_asr/<short>/`.
- A3 on cuda appends GPU-computed parts to sets the laptop lanes started on CPU (float32, TF32 off on both: the
  differences are at float32 rounding). To keep a set single-device, stop the laptop lane for that task before
  packing `results/bench/`, or drop the task from `TASKS`.
- Phase B restricts the per-head spectral measures to the first `SPECTRAL_HEADS=64` heads of the model's attribution
  ranking, as the G2 benchmark tasks did for the 1B: the eigendecompositions run on the CPU, scale with the number
  of heads, and at 1,024 heads (32 x 32) would dominate the whole phase. `SPECTRAL_HEADS=0` restores all heads. The gate's
  spectral readout reads at most 64 heads, so it is unaffected; the per-head spectral specificity tables then cover
  64 heads only.
- Eager attention is required for every per-head feature (they read the attention weights); LEASH and InstABoost use
  the custom eager functions of `scripts/capture_clip.py` and `scripts/bench_asr.py`. See `scripts/model_ids.py`.
- Grouped-query attention: the head outputs repeat each key-value head's values over its query group, so arrays are
  `[L, H, d_head]`: 16 x 32 x 64 (Llama-3.2-1B), 32 x 32 x 128 (Llama-3.1-8B), 28 x 28 x 128 (Qwen2.5-7B),
  28 x 12 x 128 (Qwen2.5-1.5B). TaskTracker reads layers `baselines.tasktracker.layers_for(L)`: (0, 3, 7, 11, 15),
  (0, 7, 15, 23, 31), (0, 6, 13, 20, 27).
- Meta-SecAlign (or any PEFT defence) is an optional arm: `BENCH_ARGS="--adapter <path or repo> --adapter-data-role input"`
  for the Llama-3.1-8B run; the arm is skipped cleanly when peft or the adapter is missing.

## Memory and time per step

Estimates for an A100 80GB, float32, TF32 off, from the laptop's measured rates (CPU-bound parts) and the previous
pod's clip_topk run (544 prompts x 87 arms in 448 s on the 1B). They are planning numbers, not measurements on this
pod: replace them with the logged times after the first model. Forward passes count model calls (a batched decode
step is one call).

### Phase A (Llama-3.2-1B-Instruct)

| step | work | forward passes | GPU memory | time |
|---|---|---|---|---|
| A1 clip_topk k = 159, 192, 256 | 546 prompts x 67 arms, 24 tokens | 546 prefix + 1,092 batched generate calls x 25 steps = about 28k | about 8 GB | 10 min |
| A2 encoder baseline | PIGuard fine-tune on the train set, then 6,621 x 3 texts scored | about 20k scoring passes plus the fine-tune (DeBERTa-base) | about 6 GB | 20 min |
| A3 G2 tasks | 7,742 pairs left to extract and 8,092 to pass through the baselines (7 untouched tasks, 4 partial, as of 17 Dec) | 3 per pair (extraction) + 8 per pair (baseline pass) = about 88k | about 6 GB per worker | about 9 h with 6 workers x 2 threads (spectral measures on the CPU, 20-30 s per pair per worker; scales with the CPU count); classifiers about 20 min per task |
| A3 gate G2 | CPU, all 12 tasks | none | none | 30-60 min |
| A4 look-alike capture | 1,189 pairs x 5 prompts | 5,945 | about 6 GB | 15 min |
| A5 bench_asr (1B) | 1,590 prompts x 33 arms | 1,590 prefix + about 175k batched decode calls (28 shared arms) + 3 x about 11k (prompt-level arms) | about 12 GB | 1.5 h |

### Phase B, per model

| step | work | forward passes | GPU memory (8B / 7B / 1.5B) | time (8B, 7B / 1.5B) |
|---|---|---|---|---|
| B01 pairs | 2,207 pairs, tokenizer only, 6 chunks | none | none (CPU, about 3 GB RAM per chunk) | 10 min |
| B02 attribution | train 1,018 + test_id 421 pairs | 2 forwards + 1 backward per pair = about 4.3k | about 45 / 42 / 10 GB | 40 / 10 min |
| B03 thresholds | 300 clean prompts | 300 | about 36 / 34 / 8 GB | 3 min |
| B04 extraction | 2,207 pairs x 3 prompts, spectral at 64 heads | 6,621 | about 36 GB per worker (2 workers) / 8 GB (4 workers) | 2.5 h / 1 h (CPU-bound) |
| B05-B07 analysis, capture heads, A1 | CPU (sign-flip permutations, bootstraps) | none (B07 reads stored pairs) | none | 30-60 min |
| B08 head outputs | 6,621 prompts | 6,621 | about 36 / 8 GB | 25 / 10 min; disk 4.6 / 3.5 / 1.3 GB |
| B09 baseline passes | 2,207 pairs x 8 prompts + 200 x 2 Rennervate | about 18k | about 36 GB per worker / 8 GB | 30 / 10 min |
| B10 Attention Tracker heads | 60 prompts | 60 | about 34 / 8 GB | 2 min |
| B11 gate G1 | classifiers on 6,621 x 3 texts, then every detector (values@external has 131k / 100k / 43k features) | none | PIGuard about 3 GB | 1-2 h, RAM 20-30 GB |
| B12 bench_asr | 1,590 prompts x 33 arms | as A5 | about 50 / 12 GB | 3 h / 1 h (bfloat16 about half) |

Per 7-8B model about 9 h, the 1.5B about 4 h; phase B about 22 h. Disk per model about 10 GB of results; models
about 40 GB in `$HF_HOME`. Plan a container disk of at least 80 GB and a volume of at least 60 GB.

Sizing rule: workers x THREADS <= CPUs from `limits.sh`; workers x per-worker GPU memory <= 70 GB; check
`memory.max` against workers x 6 GB of RAM (extraction) and 30 GB for B11.

## Launch sheet (fill before each launch)

```
date (UTC):                         pod id / GPU:               driver / CUDA:
limits.sh  memory.max:              cpu.max (CPUs):            /dev/shm:
           disk / free:             /workspace free:           GPU memory free:
setup.sh   RUN_EXIT_CODE:           torch / CUDA (torch):      dry run peak GPU:
phase / steps:                      MODELS:                    DTYPE:
THREADS:      G2_WORKERS / EXTRACT_WORKERS:     SPECTRAL_HEADS:     N_BUILD:
per-worker footprint measured (RAM / GPU) on the first step:
expected end (UTC):                 check-in times:
outputs to copy back:               token removed / revoked:
```
