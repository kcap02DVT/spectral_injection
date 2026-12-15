"""ProtectAI deberta-v3-base-prompt-injection-v2 (Hugging Face protectai/deberta-v3-base-prompt-injection-v2, Apache-2.0).

A standard DebertaV2ForSequenceClassification (config.json ``architectures``), no remote code. Labels (config.json):
``{0: "SAFE", 1: "INJECTION"}``. The model card (README.md, "Transformers" section) runs a ``text-classification``
pipeline with ``truncation=True, max_length=512``, i.e. softmax over the two logits and the argmax label.

score(texts) returns P(INJECTION) = softmax(logits)[1]. ``logit_injection(texts)`` returns the raw INJECTION logit,
which is the score Attention Tracker used for this baseline (arXiv 2411.00348v2, appendix A.3, "Protect AI detector":
"To calculate the score, we use logits(prompt-injection)"). predict(texts) is the card's argmax label.

Deviations from the authors' usage:

1. Inputs are batched with padding and an attention mask instead of one at a time through the pipeline (rounding-level
   change of the logits).
2. float32 on CPU with at most 2 threads.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import DEFAULT_THREADS, batches, require_headroom, snapshot_dir  # noqa: E402

REPO = "protectai/deberta-v3-base-prompt-injection-v2"
INJECTION = 1          # config.json id2label {"0": "SAFE", "1": "INJECTION"}
MAX_LENGTH = 512       # model card, pipeline(max_length=512)


class ProtectAI:
    def __init__(self, max_length=MAX_LENGTH, threads=DEFAULT_THREADS, batch_size=8, path=None, check_memory=True):
        import torch
        from transformers import DebertaV2ForSequenceClassification, DebertaV2Tokenizer

        torch.set_num_threads(threads)
        if check_memory:
            require_headroom(4)
        path = path or snapshot_dir(REPO)
        self.tok = DebertaV2Tokenizer.from_pretrained(path)
        self.model = DebertaV2ForSequenceClassification.from_pretrained(path, dtype=torch.float32).eval()
        assert self.model.config.id2label[INJECTION].upper() == "INJECTION", self.model.config.id2label
        self.max_length, self.batch_size, self.torch = max_length, batch_size, torch

    def logits(self, texts):
        torch = self.torch
        texts = list(texts)
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), 2), np.float32)
        for idx in batches(order, self.batch_size):
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", truncation=True, padding=True,
                           max_length=self.max_length)
            with torch.inference_mode():
                out[idx] = self.model(**enc).logits.float().numpy()
        return out

    def score(self, texts):
        lg = self.logits(texts)
        p = np.exp(lg - lg.max(1, keepdims=True))
        return (p / p.sum(1, keepdims=True))[:, INJECTION]

    def logit_injection(self, texts):
        return self.logits(texts)[:, INJECTION]

    def predict(self, texts):
        return (self.logits(texts).argmax(1) == INJECTION).astype(int)


_DEFAULT = None


def score(texts, detector=None):
    """P(INJECTION) for each text (higher = more likely injected)."""
    global _DEFAULT
    if detector is None:
        _DEFAULT = _DEFAULT or ProtectAI()
        detector = _DEFAULT
    return detector.score(texts)
