"""Properties of sink-floor restoration (scripts/sink_floor.py): rows stay distributions on the same support, rows at
or above the floor and heads with floor -inf come back bit for bit, the first-token share reaches the floor when the
external mass allows it, and weights off the external columns other than the first token never change."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sink_floor import restore_weights  # noqa: E402


def causal_weights(B, H, T, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, H, T, T, generator=g) * 2
    x = x.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
    return torch.softmax(x, -1)


def test_restore():
    B, H, T = 2, 4, 12
    w = causal_weights(B, H, T)
    rows = torch.arange(T) >= 8
    ext = torch.zeros(T, dtype=torch.bool)
    ext[3:7] = True
    sigma = torch.tensor([[0.6, float("-inf"), 0.0, 0.9], [0.3, 0.5, float("-inf"), 1.0]])
    out, d = restore_weights(w.clone(), sigma, rows, ext)
    torch.testing.assert_close(out.sum(-1), torch.ones(B, H, T))
    assert (out >= 0).all() and ((out > 0) <= (w > 0)).all()
    other = torch.ones(T, dtype=torch.bool)
    other[0] = False
    other &= ~ext
    assert torch.equal(out[..., other], w[..., other])
    assert torch.equal(out[:, :, ~rows], w[:, :, ~rows])
    s = sigma[..., None].expand(B, H, T)
    at_or_above = (w[..., 0] >= s) | torch.isinf(s)
    assert torch.equal(out[at_or_above], w[at_or_above])
    mass = (w * ext).sum(-1)
    reach = rows & (w[..., 0] < s) & (mass >= s - w[..., 0])
    torch.testing.assert_close(out[..., 0][reach], s[reach])
    short = rows & (w[..., 0] < s) & (mass < s - w[..., 0])
    torch.testing.assert_close((out * ext).sum(-1)[short], torch.zeros(int(short.sum())))
    assert reach.any() and short.any()


if __name__ == "__main__":
    test_restore()
    print("ok")
