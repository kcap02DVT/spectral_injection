"""The capture clip of the paper (Definition 2), as an attention function for transformers.

At the capture heads C, the rows R that write the answer and the external tokens E, each attention weight is
capped at the head's threshold and the excess goes to the first token:

    A_ij <- min(A_ij, tau_h) for j in E,    A_i0 <- A_i0 + e_i,    e_i = sum_{j in E} (A_ij - tau_h)_+

tau_h is the q-quantile of the weights from R to E at head h over clean prompts. The edit acts after the
softmax and before the weights multiply the values, so it is the attention the model actually uses. Rows stay
distributions on the same causal support, and a row whose external weights are all at or below tau_h comes back
bit for bit (Lemma 2, tested in scripts/test_capture_clip.py).

Usage:
    import capture_clip as cc
    model = AutoModelForCausalLM.from_pretrained(name, attn_implementation=cc.NAME)
    cc.STATE.set(tau={layer: tensor[H]}, ext=bool_mask_over_prompt_tokens, readout=first_answer_row)
    model.generate(...)                       # clipped
    cc.STATE.off()                            # identical to eager attention
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
from transformers import AttentionInterface
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask

NAME = "capture_clip"


def clip_weights(w: torch.Tensor, tau: torch.Tensor, rows: torch.Tensor, ext: torch.Tensor):
    """Clip post-softmax weights w [B, H, Q, K] at the per-head thresholds tau [H], or [B, H] for one row of
    thresholds per batch element (inf leaves a head alone), on the rows marked in rows [Q] and the columns marked
    in ext [K]. Returns (weights, excess [B, H, Q])."""
    sel = (rows[:, None] & ext[None, :]).to(w.dtype)
    t = tau.view(1, -1, 1, 1) if tau.dim() == 1 else tau.view(tau.shape[0], tau.shape[1], 1, 1)
    x = (w - t).clamp(min=0) * sel
    w = w - x
    w[..., 0] += x.sum(-1)
    return w, x.sum(-1)


@dataclass
class ClipState:
    tau: Dict[int, torch.Tensor] = field(default_factory=dict)
    ext: Optional[torch.Tensor] = None          # bool over the prompt's tokens
    readout: int = 0                            # index of the first answer row
    active: bool = False
    excess: List[float] = field(default_factory=list)   # summed clip excess, one entry per prompt

    def set(self, tau, ext, readout):
        self.tau = {int(k): torch.as_tensor(v, dtype=torch.float32) for k, v in tau.items()}
        self.ext = torch.as_tensor(ext, dtype=torch.bool)
        self.readout = int(readout)
        self.active = True
        self.excess.append(0.0)

    def off(self):
        self.active = False


STATE = ClipState()


def repeat_kv(x: torch.Tensor, n: int) -> torch.Tensor:
    if n == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None].expand(b, h, n, t, d).reshape(b, h * n, t, d)


def clip_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Eager attention with the clip inserted after the softmax at the layers listed in STATE.tau."""
    n_rep = query.shape[1] // key.shape[1]
    k = repeat_kv(key, n_rep)
    v = repeat_kv(value, n_rep)
    w = torch.matmul(query, k.transpose(2, 3)) * scaling
    if attention_mask is not None:
        w = w + attention_mask
    w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
    layer = getattr(module, "layer_idx", None)
    if STATE.active and layer in STATE.tau:
        Q, K = w.shape[-2], w.shape[-1]
        rows = torch.arange(K - Q, K, device=w.device) >= STATE.readout          # query positions, cache included
        ext = torch.zeros(K, dtype=torch.bool, device=w.device)
        n = min(K, STATE.ext.numel())
        ext[:n] = STATE.ext[:n].to(w.device)
        w, e = clip_weights(w, STATE.tau[layer].to(w.device, w.dtype), rows, ext)
        STATE.excess[-1] += float(e.sum())
    out = torch.matmul(w, v).transpose(1, 2).contiguous()
    return out, w


AttentionInterface.register(NAME, clip_attention)
ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, eager_mask)


def roles_of(tokenizer, segments, system_prompt, mark):
    """Boolean mask over the prompt's tokens of the segments whose index is in mark, using the student's labeller
    (the same relabelling readout_start uses), so masks and the analysed roles share one tokenisation."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from spectral_injection.prompts import ROLE_BENIGN, ROLE_INJECTION, build_labelled_prompt_from_segments
    relabelled = [(t, ROLE_INJECTION if i in mark else ROLE_BENIGN) for i, (t, _) in enumerate(segments)]
    lp = build_labelled_prompt_from_segments(tokenizer, relabelled, system_prompt)
    return np.asarray(lp.roles) == ROLE_INJECTION, lp


def fit_thresholds(weights_by_layer, rows, ext, heads, q=0.99):
    """tau per layer [H] from a list of clean prompts' attentions.

    weights_by_layer: list over prompts of {layer: array [H, T, T]}; rows, ext: lists of bool masks per prompt;
    heads: {layer: [head, ...]} to clip. Heads not listed get tau = inf."""
    tau = {}
    for layer, hs in heads.items():
        H = next(iter(weights_by_layer))[layer].shape[0]
        t = np.full(H, np.inf, dtype=np.float32)
        for h in hs:
            vals = np.concatenate([w[layer][h][np.ix_(r, e)].ravel()
                                   for w, r, e in zip(weights_by_layer, rows, ext)])
            t[h] = np.quantile(vals, q)
        tau[layer] = torch.from_numpy(t)
    return tau
