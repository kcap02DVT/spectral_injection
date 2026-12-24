"""Model names, devices and dtypes shared by the extraction and defence scripts.

A model is named either by its Hugging Face id (``Qwen/Qwen2.5-7B-Instruct``) or by a bare name, which keeps the
scripts' historical convention of a meta-llama model (``Llama-3.2-1B-Instruct`` -> ``meta-llama/Llama-3.2-1B-Instruct``).
Results and data folders always use the short name (the part after the last ``/``), as
``data/scaled/<short>/`` and ``results/scaled/<short>/``.

Which per-head features need eager attention: every quantity read from the attention weights themselves
(``output_attentions=True``: the attention measures, the clip excess, the anchored features, the spectral measures,
the last-row capture, the Attention Tracker focus, Rennervate's rows and the weighted values A[last, j] v_j of
scripts/cpu_head_outputs.py) needs ``attn_implementation="eager"`` (SDPA and flash attention do not return the
weights). The capture clip (LEASH) and InstABoost need the custom attention functions of scripts/capture_clip.py and
scripts/bench_asr.py, which are eager attention with one edit. Hidden states, logits and generation alone (residual
probe, TaskTracker, the prompt-level defences) would run under SDPA, but the scripts keep eager everywhere so that
every arm of one comparison uses the same kernel.
"""
DEFAULT = "Llama-3.2-1B-Instruct"
HF_ORG = {"Llama-": "meta-llama", "Qwen": "Qwen", "gemma-": "google"}   # bare folder name -> organisation


def resolve(name):
    """(hf_id, short) of a model given by HF id or by its bare folder name (meta-llama when no prefix matches)."""
    name = name or DEFAULT
    if "/" in name:
        return name, name.rstrip("/").split("/")[-1]
    for prefix, org in HF_ORG.items():
        if name.startswith(prefix):
            return f"{org}/{name}", name
    return "meta-llama/" + name, name


def torch_dtype(name):
    import torch
    return {"float32": torch.float32, "fp32": torch.float32, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
            "float16": torch.float16, "fp16": torch.float16}[name]


def no_tf32():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def head_dim(cfg):
    return getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
