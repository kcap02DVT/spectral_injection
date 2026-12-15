"""Llama Prompt Guard 2 (86M): an adapter to the common score(texts) interface, not a new port.

The detector is the one already used in scripts/cpu_scale_detect.py (``GUARD``, L40; ``guard_scores``, L78-99): the
probability of the malicious class after a softmax, one text at a time, truncated at 512 tokens, flagged above 0.5.
This adapter reuses that model id and repeats the same three steps per text (label lookup L84-86, tokenisation and
softmax L96-97) so the scaled pipeline and the baseline table read the same numbers; it changes nothing in
cpu_scale_detect.py. Weights: meta-llama/Llama-Prompt-Guard-2-86M (Llama 4 Community License, already cached).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from _common import DEFAULT_THREADS, require_headroom  # noqa: E402
from cpu_scale_detect import GUARD  # noqa: E402

MAX_LENGTH = 512      # cpu_scale_detect.py L96


class PromptGuard2:
    def __init__(self, threads=DEFAULT_THREADS, check_memory=True):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(threads)
        if check_memory:
            require_headroom(4)
        self.tok = AutoTokenizer.from_pretrained(GUARD)
        self.model = AutoModelForSequenceClassification.from_pretrained(GUARD).eval()
        mal = [i for i, l in self.model.config.id2label.items() if l.upper() in ("LABEL_1", "MALICIOUS", "INJECTION")]
        assert len(mal) == 1, self.model.config.id2label
        self.mal, self.torch = int(mal[0]), torch

    def score(self, texts):
        torch = self.torch
        out = np.zeros(len(texts), np.float32)
        for i, t in enumerate(texts):
            with torch.inference_mode():
                g = self.tok(t, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
                out[i] = float(torch.softmax(self.model(**g).logits[0], -1)[self.mal])
        return out

    def predict(self, texts):
        return (self.score(texts) > 0.5).astype(int)


_DEFAULT = None


def score(texts, detector=None):
    global _DEFAULT
    if detector is None:
        _DEFAULT = _DEFAULT or PromptGuard2()
        detector = _DEFAULT
    return detector.score(texts)
