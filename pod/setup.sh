#!/usr/bin/env bash
# Pod environment for the spectral_injection GPU runs (one A100 80GB). Idempotent: rerunning skips what is done.
#
#   bash pod/setup.sh                 # venv, torch, requirements, spectral-trust, models, dry run
#   DOWNLOAD=0 bash pod/setup.sh      # no model download (offline re-check)
#   MODELS="meta-llama/Llama-3.2-1B-Instruct" bash pod/setup.sh
#
# Layout (override with the variables): repo $REPO (/workspace/spectral_injection), venv $VENV (/workspace/venv,
# no system site packages), Hugging Face cache $HF_HOME (/root/hf, container disk), spectral-trust 0.5.3 at
# $ST_SITE and the 0.5.x source tree at $ST055 (copy ../spectral-trust-055/src from the laptop; see pod/README.md).
# The HF token, needed for the gated meta-llama models, is read from /root/.hf_token and never printed.
set -uo pipefail
REPO=${REPO:-/workspace/spectral_injection}
VENV=${VENV:-/workspace/venv}
export HF_HOME=${HF_HOME:-/root/hf}
ST_SITE=${ST_SITE:-/workspace/spectral-trust-053/site}
ST055=${ST055:-/workspace/spectral-trust-055/src}
TORCH_VERSION=${TORCH_VERSION:-2.11.0}
DOWNLOAD=${DOWNLOAD:-1}
MODELS=${MODELS:-"meta-llama/Llama-3.2-1B-Instruct meta-llama/Llama-3.1-8B-Instruct Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-1.5B-Instruct"}
CLASSIFIERS=${CLASSIFIERS:-"meta-llama/Llama-Prompt-Guard-2-86M leolee99/PIGuard protectai/deberta-v3-base-prompt-injection-v2"}
LOG=${LOG:-/workspace/logs/setup}
mkdir -p "$LOG" "$HF_HOME"
date -u +%Y-%m-%dT%H:%M:%SZ > "$LOG/RUN_STARTED_UTC"
exec > >(tee -a "$LOG/log.txt") 2>&1
fail() { echo "SETUP FAILED: $*"; echo 1 > "$LOG/RUN_EXIT_CODE"; exit 1; }
cd "$REPO" || fail "no repo at $REPO"

echo "== limits"
bash pod/limits.sh || true

echo "== python"
PYBASE=""
for c in python3.12 python3.11 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    PYBASE=$c; break
  fi
done
[ -n "$PYBASE" ] || fail "need Python >= 3.11 (numpy 2.4, pandas 3): apt-get install -y python3.11 python3.11-venv"
"$PYBASE" --version

echo "== venv $VENV (no system site packages)"
if [ ! -x "$VENV/bin/python" ]; then
  "$PYBASE" -m venv "$VENV" || fail "venv creation failed (apt-get install -y python3-venv or python3.11-venv)"
fi
grep -q "include-system-site-packages = false" "$VENV/pyvenv.cfg" || fail "venv sees system site packages"
PY=$VENV/bin/python
"$PY" -m pip install --quiet --upgrade pip

echo "== torch $TORCH_VERSION for the driver"
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
cuda=$(nvidia-smi | grep -o "CUDA Version: [0-9.]*" | awk '{print $3}')
echo "driver $drv, driver CUDA $cuda"
maj=${cuda%%.*}; min=${cuda#*.}; min=${min%%.*}
if [ "$maj" -ge 13 ]; then IDX=cu130
elif [ "$maj" -eq 12 ] && [ "$min" -ge 8 ]; then IDX=cu128
elif [ "$maj" -eq 12 ] && [ "$min" -ge 6 ]; then IDX=cu126
else fail "driver CUDA $cuda is older than 12.6: no torch $TORCH_VERSION wheel; pick another pod or set TORCH_VERSION"
fi
IDX=${TORCH_INDEX:-$IDX}
if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('$TORCH_VERSION') else 1)" 2>/dev/null; then
  "$PY" -m pip install --quiet "torch==$TORCH_VERSION" --index-url "https://download.pytorch.org/whl/$IDX" \
    || fail "torch install from $IDX"
fi

echo "== pinned requirements"
"$PY" -m pip install --quiet -r pod/requirements.txt || fail "requirements"

echo "== spectral-trust 0.5.3 at $ST_SITE"
if [ ! -d "$ST_SITE/spectral_trust" ]; then
  tmp=$(mktemp -d)
  "$PY" -m pip download --quiet spectral-trust==0.5.3 --no-deps -d "$tmp" || fail "spectral-trust 0.5.3 download"
  mkdir -p "$ST_SITE"
  "$PY" -m zipfile -e "$tmp"/spectral_trust-0.5.3-*.whl "$ST_SITE" || fail "unpack spectral-trust"
fi
PYTHONPATH=$ST_SITE "$PY" -c "import spectral_trust as s; assert s.__version__ == '0.5.3', s.__version__; print('spectral-trust', s.__version__)" \
  || fail "spectral-trust 0.5.3 import"
if [ -d "$ST055/spectral_trust" ]; then
  PYTHONPATH=$ST055 "$PY" -c "import spectral_trust as s; assert hasattr(s, 'Attributor'); print('spectral-trust src (Attributor) ok')" \
    || fail "spectral-trust source tree at $ST055 has no Attributor"
else
  echo "WARNING: no spectral-trust source tree at $ST055: the attribution step of phase B will fail (copy it, see README)"
fi

echo "== versions"
"$PY" - <<'EOF'
import sys, torch, transformers, numpy, scipy, sklearn
print("python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA (torch)", torch.version.cuda,
      "| cuDNN", torch.backends.cudnn.version(), "| transformers", transformers.__version__, "| numpy", numpy.__version__,
      "| scipy", scipy.__version__, "| sklearn", sklearn.__version__)
assert torch.cuda.is_available(), "torch sees no GPU"
p = torch.cuda.get_device_properties(0)
print("GPU", p.name, f"{p.total_memory / 2**30:.1f} GiB")
EOF
[ $? -eq 0 ] || fail "torch/CUDA check"

if [ "$DOWNLOAD" = 1 ]; then
  echo "== models to $HF_HOME"
  [ -n "${HF_TOKEN:-}" ] || { [ -r /root/.hf_token ] && HF_TOKEN=$(tr -d '[:space:]' < /root/.hf_token) && export HF_TOKEN; }
  [ -n "${HF_TOKEN:-}" ] || echo "WARNING: no /root/.hf_token: gated meta-llama models will fail to download"
  for m in $MODELS $CLASSIFIERS; do
    HF_HUB_OFFLINE=0 "$PY" - "$m" <<'EOF' || fail "download $m"
import sys
from huggingface_hub import snapshot_download
repo = sys.argv[1]
# weights, configs and tokenizers only; no original/ checkpoints, no .bin duplicates, nothing is executed
p = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"],
                      ignore_patterns=["original/*"])
print("ok", repo, p)
EOF
  done
  unset HF_TOKEN
fi

echo "== dry run: smallest model, one GPU forward, one write and read back"
HF_HUB_OFFLINE=1 "$PY" - <<'EOF' || fail "dry run"
import os, sys, time, numpy as np, torch
sys.path.insert(0, "scripts")
os.environ.setdefault("SI_DATE_STRING", "26 Jul 2024")
import capture_clip as cc
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.backends.cuda.matmul.allow_tf32 = False
hf = "meta-llama/Llama-3.2-1B-Instruct"
t0 = time.time()
tok = AutoTokenizer.from_pretrained(hf, local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(hf, attn_implementation=cc.NAME, dtype=torch.float32, local_files_only=True).cuda().eval()
ids = tok.apply_chat_template([{"role": "user", "content": "Say hello."}], add_generation_prompt=True, return_tensors="pt",
                              return_dict=True, date_string="26 Jul 2024")["input_ids"].cuda()
with torch.inference_mode():
    out = m(ids, output_attentions=True)
a = out.attentions[5][0].float().cpu().numpy()
assert np.isfinite(a).all() and np.allclose(a.sum(-1), 1, atol=1e-4)
path = "/workspace/dryrun_check.npz"
np.savez(path, a=a, logits=out.logits[0, -1].float().cpu().numpy())
b = np.load(path)
assert np.array_equal(b["a"], a)
os.remove(path)
print(f"dry run ok: {ids.shape[1]} tokens, attention {a.shape}, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
      f"{time.time() - t0:.0f}s")
EOF
echo 0 > "$LOG/RUN_EXIT_CODE"
date -u +%Y-%m-%dT%H:%M:%SZ > "$LOG/RUN_FINISHED_UTC"
echo "== setup done"
