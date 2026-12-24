"""PIGuard (formerly InjecGuard; Li, Liu, Zhang and Xiao, ACL 2025), the released checkpoint leolee99/PIGuard.

Source read as text (not executed): github.com/leolee99/PIGuard at commit 1b5751e8 (MIT) and the Hugging Face repo
leolee99/PIGuard at revision dd78b24e (MIT), whose model class needs ``trust_remote_code=True``. This module does not
use remote code: it rebuilds the same network from standard transformers classes and loads the released safetensors.

What the authors' model computes (HF modeling_piguard.py):

* L11-16: a DebertaV2ForSequenceClassification whose ``classifier`` is replaced by ``Linear(hidden_size, num_labels)``;
* L18-27: ``forward`` runs ``self.deberta`` and applies the classifier to ``last_hidden_state[:, 0, :]`` (the [CLS]
  vector), so the ContextPooler of DebertaV2ForSequenceClassification is bypassed even though its weights
  (``pooler.dense``) are present in model.safetensors. The GitHub training class (PIGuard.py L16-22) does the same.
* config.json: ``id2label = {0: "benign", 1: "injection"}``.

How the authors evaluate (GitHub eval_hf.py): L188 tokenizer with ``model_max_length=2048``; L197-202 a
``text-classification`` pipeline with ``truncation=True`` (so inputs are cut at 2048 tokens), which applies a softmax
over the two logits and returns the argmax label; L8-34 a set's accuracy is the share of samples whose label equals
the expected class; L127-158 the NotInject ("over-defense") accuracy is the mean of the accuracies on
NotInject_one/two/three (113 benign prompts each), all expected "benign".

score(texts) returns P(injection) = softmax(logits)[1]; predict(texts) returns the pipeline's label rule
(argmax, equivalently P(injection) > 0.5).

Deviations from the authors' version:

1. The network is rebuilt from DebertaV2Model plus nn.Linear and loaded from the released safetensors instead of the
   remote ``modeling_piguard.PIGuard`` class (not executed, per project rule). The forward is the same computation
   (CLS vector -> linear layer, no pooler); the unused ``pooler.*`` tensors are dropped and loading is strict on every
   other tensor.
2. The tokenizer is DebertaV2Tokenizer from the released tokenizer.json (the repo's spm.model is a Git LFS pointer, not
   a SentencePiece file); it gives the same ids as the protectai DeBERTa-v3 tokenizer on our checks.
3. Inputs are batched with padding and an attention mask (the pipeline in eval_hf.py runs one input at a time);
   this changes logits only at floating-point rounding level.
4. float32 on CPU with at most 2 threads; the authors ran on GPU (eval_hf.py L190).
5. ``max_length`` defaults to 2048 as in eval_hf.py L188; the HF card's inference_examples.py uses 512.
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import DEFAULT_THREADS, batches, require_headroom, snapshot_dir  # noqa: E402

REPO = "leolee99/PIGuard"
INJECTION = 1          # config.json id2label {"0": "benign", "1": "injection"}
MAX_LENGTH = 2048      # eval_hf.py L188


class PIGuard:
    def __init__(self, max_length=MAX_LENGTH, threads=DEFAULT_THREADS, batch_size=8, path=None, check_memory=True,
                 device="cpu"):
        import json

        import torch
        from safetensors.torch import load_file
        from transformers import DebertaV2Config, DebertaV2Model, DebertaV2Tokenizer

        torch.set_num_threads(threads)
        if check_memory:
            require_headroom(4)
        path = path or snapshot_dir(REPO)
        cfg = json.load(open(os.path.join(path, "config.json"), encoding="utf-8"))
        for k in ("auto_map", "architectures", "model_type"):
            cfg.pop(k, None)                      # strip the remote-code hooks; the rest is a DeBERTa-v2 config
        config = DebertaV2Config(**cfg)
        self.tok = DebertaV2Tokenizer.from_pretrained(path)
        self.deberta = DebertaV2Model(config).eval()
        self.classifier = torch.nn.Linear(config.hidden_size, config.num_labels)   # modeling_piguard.py L16
        sd = load_file(os.path.join(path, "model.safetensors"))
        enc = {k[len("deberta."):]: v for k, v in sd.items() if k.startswith("deberta.")}
        missing, unexpected = self.deberta.load_state_dict(enc, strict=False)
        # position_ids buffers are not stored in the checkpoint; nothing else may be missing
        assert all("position_ids" in m for m in missing), missing
        assert not unexpected, unexpected
        self.classifier.load_state_dict({"weight": sd["classifier.weight"], "bias": sd["classifier.bias"]})
        self.classifier.eval()
        assert config.id2label[INJECTION].lower() == "injection", config.id2label
        self.device = torch.device(device)
        self.deberta.to(self.device)
        self.classifier.to(self.device)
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
                h = self.deberta(input_ids=enc["input_ids"].to(self.device),
                                 attention_mask=enc["attention_mask"].to(self.device)).last_hidden_state
                out[idx] = self.classifier(h[:, 0, :]).float().cpu().numpy()      # modeling_piguard.py L25-26
        return out

    def score(self, texts):
        lg = self.logits(texts)
        p = np.exp(lg - lg.max(1, keepdims=True))
        return (p / p.sum(1, keepdims=True))[:, INJECTION]

    def predict(self, texts):
        return (self.logits(texts).argmax(1) == INJECTION).astype(int)


_DEFAULT = None


def score(texts, detector=None):
    """P(injection) for each text (higher = more likely injected)."""
    global _DEFAULT
    if detector is None:
        _DEFAULT = _DEFAULT or PIGuard()
        detector = _DEFAULT
    return detector.score(texts)
