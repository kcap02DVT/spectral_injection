"""Sink-floor restoration (ICML2027_PLAN.md, registration of 16 December 2026), as an attention function.

At the edited heads, the rows that write the answer and the external tokens E, a row whose share on the first token
is below the head's floor sigma_h gets the deficit back from the external tokens, every external weight scaled by
the same factor:

    d_i = min(sigma_h - A_i0, sum_{j in E} A_ij)_+,    A_ij <- A_ij (1 - d_i / sum_{j in E} A_ij) for j in E,
    A_i0 <- A_i0 + d_i

Rows stay distributions on the same causal support, and a row at or above the floor comes back bit for bit
(scripts/test_sink_floor.py). The attention function also applies the capture clip of scripts/capture_clip.py when
that module's state is active, so one model serves both kinds of arm.

Usage:
    import sink_floor as sf
    model = AutoModelForCausalLM.from_pretrained(name, attn_implementation=sf.NAME)
    sf.STATE.set(sigma={layer: tensor[H] or [B, H]}, ext=bool_mask, readout=first_answer_row)   # -inf: no edit
    model.generate(...)
    sf.STATE.off()
"""
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
from transformers import AttentionInterface
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask

import capture_clip as cc

NAME = "sink_floor"


def restore_weights(w: torch.Tensor, sigma: torch.Tensor, rows: torch.Tensor, ext: torch.Tensor):
    """Raise the first-token weight of w [B, H, Q, K] to sigma [H] or [B, H] on the rows marked in rows [Q], taking
    the deficit from the columns marked in ext [K] in proportion. Returns (weights, moved mass [B, H, Q])."""
    s = sigma.view(1, -1, 1) if sigma.dim() == 1 else sigma.view(sigma.shape[0], sigma.shape[1], 1)
    e = ext.to(w.dtype)
    mass = (w * e).sum(-1)                                                  # [B, H, Q]
    d = torch.minimum((s - w[..., 0]).clamp(min=0), mass) * rows.to(w.dtype)
    scale = torch.where(mass > 0, 1 - d / mass.clamp(min=torch.finfo(w.dtype).tiny), torch.ones_like(mass))
    w = w * (1 - e + e * scale[..., None])
    w[..., 0] += d
    return w, d


@dataclass
class FloorState:
    sigma: Dict[int, torch.Tensor] = field(default_factory=dict)
    ext: Optional[torch.Tensor] = None
    readout: int = 0
    active: bool = False

    def set(self, sigma, ext, readout):
        self.sigma = {int(k): torch.as_tensor(v, dtype=torch.float32) for k, v in sigma.items()}
        self.ext = torch.as_tensor(ext, dtype=torch.bool)
        self.readout = int(readout)
        self.active = True

    def off(self):
        self.active = False


STATE = FloorState()


def floor_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Eager attention with sink-floor restoration (or the capture clip) after the softmax."""
    n_rep = query.shape[1] // key.shape[1]
    k = cc.repeat_kv(key, n_rep)
    v = cc.repeat_kv(value, n_rep)
    w = torch.matmul(query, k.transpose(2, 3)) * scaling
    if attention_mask is not None:
        w = w + attention_mask
    w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
    layer = getattr(module, "layer_idx", None)
    for st in (STATE, cc.STATE):
        table = st.sigma if st is STATE else st.tau
        if st.active and layer in table:
            Q, K = w.shape[-2], w.shape[-1]
            rows = torch.arange(K - Q, K) >= st.readout
            ext = torch.zeros(K, dtype=torch.bool)
            n = min(K, st.ext.numel())
            ext[:n] = st.ext[:n]
            if st is STATE:
                w, _ = restore_weights(w, table[layer].to(w.dtype), rows, ext)
            else:
                w, e = cc.clip_weights(w, table[layer].to(w.dtype), rows, ext)
                st.excess[-1] += float(e.sum())
    out = torch.matmul(w, v).transpose(1, 2).contiguous()
    return out, w


AttentionInterface.register(NAME, floor_attention)
ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, eager_mask)
