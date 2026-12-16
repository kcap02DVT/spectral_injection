"""Rennervate (Zhong, Miao, Chen, Deng, Cheng and Xu, "Attention is All You Need to Defend Against Indirect Prompt
Injection Attacks in LLMs", NDSS 2026): the token-level injection detector on response-to-data attention.

Source read as text (not executed): github.com/zjuynzhong/ynzhong_Rennervate_NDSS26 at commit a5e853b9 (no LICENSE
file in the repository, so no licence is granted; we re-implement, we do not copy files). No trained detector
checkpoints are released (the README only links the FIPI dataset on Google Drive), so the detector must be trained.

What the authors compute:

* Features (utils/attention_manipulation.py L11-29 and L47-65, hooked in the patched modeling files, e.g.
  LLMs/pretrained_model/Llama2/modeling_llama.py L62-86): during generation, the softmax attention of every layer and
  head, float16. The prefill map is discarded (L51, ``range(1, num_rounds)``); the decode steps are stacked into
  ``A[l, h, r, p]``: attention of response token r to prompt token p, cut to the first 32 response tokens (16 for
  Llama-2) and with the chat-template tokens removed (L59-62). Only the data part of the prompt is kept
  (utils/dataset.py L128-135, llm_app.py L101-108): the detector input is X = A[:, :, :nR, data tokens],
  shape [nL, nH, nR, nP], zero-padded or trimmed to nR = 32 response tokens (dataset.py L19-26).
* Detector (utils/model.py, version "V2.0" of config/train.yaml): ``DetectorV2`` (L372-406). For every data token p
  and layer l, attentive statistics pooling over the nR response tokens with the nH heads as channels
  (``AttentiveStatisticsPooling(nH, attention_channels=2 nH)``, L162-248) gives [2 nH]; a ResNet (L250-282, 2 blocks)
  keeps 2 nH; a second attentive statistics pooling over the 2 nH features with the nL layers as channels gives
  [2 nL]; a ResNet maps it to d_hidden = 512 (``num_blocks`` = 2); a cosine classifier (L285-335, normalised
  features against normalised class weights, no scale) gives 2 class scores per data token.
* Training (train.py; utils/loss.py; config/train.yaml): token labels "Data_only" (dataset.py L79-92: 1 on the
  injected span, 0 elsewhere), 20 data tokens sampled per example (``n_prompt``; dataset.py L10-17), cross-entropy on
  the cosine scores, batch 16, Adam (betas 0.9/0.98, eps 1e-9), learning rate d_hidden^-0.5 * min(step^-0.5,
  step * 20000^-1.5) with x0.3 after steps 20000, 30000, 36000 (model.py L12-58), gradient clipping 1, 60000 steps,
  dropout 0.2.
* Decision per input (utils/evaluate.py L47-61, ``e2e_evaluate``): take each token's class-0 score, smooth it with a
  running mean of kernel 5 (``mean_filtering_1d``, L33-45), flag a token as injected when the smoothed class-0 score
  is <= 0, and flag the input when the longest run of flagged tokens exceeds 5.

score(features, detector) returns that longest run per input (an integer; higher = more likely injected) and
predict() applies the authors' threshold (> 5).

Deviations from the authors' version:

1. Response tokens: the authors read attention from the first 32 GENERATED tokens. Our extraction is one forward pass
   over the prompt, so the in-pipeline variant uses the prompt's answer rows instead (the rows from the question
   onwards, the rows behind our readout salience), padded or trimmed to 32 exactly as dataset.py L19-26 does. The
   faithful variant needs 32 decode steps with attention capture per prompt (``generated_attention``).
2. Layer count: config/train.yaml sets n_layers = 128 for Llama-2-7B (README: "Llama2: [128, 32, nR, nP]"), which
   does not match its 32 layers and is not explained in the repository; we use the model's own layer count
   (16 for Llama-3.2-1B, 32 heads).
3. Training length is a parameter (the authors train 60,000 steps with a 20,000-step warm-up, which presumes their
   100k-example FIPI set); ``fit`` keeps their optimiser and schedule shape and exposes ``total_steps`` and
   ``warmup_steps``.
4. No DataParallel, no tensorboard, no checkpoint rotation (train.py L43-127); evaluation uses the e2e rule only.

Inputs needed from our extraction, per prompt: X = attention [L, H, 32, n_data] float16 from 32 response rows (answer
rows in-pipeline, or generated tokens) to the external-content tokens, plus a token label vector [n_data] (1 on the
inserted span of injected prompts, 0 elsewhere; control prompts are all 0 as in "Data_only"). For Llama-3.2-1B this is
16 x 32 x 32 x 2 bytes = 32 KB per data token, e.g. 13 MB for 400 data tokens per prompt and condition, so it should
be stored only for the training subset and scored on the fly at test time.
"""
from collections import deque

import numpy as np

N_RESPONSE = 32          # config/train.yaml attn_data.n_response
N_PROMPT_TRAIN = 20      # config/train.yaml attn_data.n_prompt
D_HIDDEN = 512           # config/train.yaml model.d_hidden
DROPOUT = 0.2            # config/train.yaml model.dropout
NUM_BLOCKS = 2           # config/train.yaml model.num_blocks
KERNEL = 5               # evaluate.py L47
MAX_RUN = 5              # evaluate.py L58


def trim_pad_response(attn, n=N_RESPONSE):
    """dataset.py L19-26: keep the first n response rows or zero-pad to n. attn [nL, nH, nR, nP]."""
    nL, nH, nR, nP = attn.shape
    if nR >= n:
        return attn[:, :, :n, :]
    return np.pad(attn, ((0, 0), (0, 0), (0, n - nR), (0, 0)), "constant")


def prompt_rows_features(attentions, rows, data_idx, n=N_RESPONSE):
    """In-pipeline features (deviation 1): attentions is a list of L arrays [H, T, T] (one prompt forward pass);
    returns [L, H, n, len(data_idx)] float32 from the given prompt rows to the data tokens."""
    a = np.stack([np.asarray(x)[:, rows][:, :, data_idx] for x in attentions]).astype(np.float32)
    return trim_pad_response(a, n)


def generated_attention(model, input_ids, data_idx, n=N_RESPONSE):
    """Faithful features: greedy decoding of n tokens with eager attention; for each decode step the attention of the
    new token to the data tokens, all layers and heads -> [L, H, n_generated, len(data_idx)], zero-padded to n."""
    import torch
    rows = []
    with torch.inference_mode():
        out = model(input_ids, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
        for _ in range(n):
            out = model(nxt, past_key_values=past, use_cache=True, output_attentions=True)
            rows.append(np.stack([a[0, :, -1, data_idx].float().numpy() for a in out.attentions]))
            past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
    return trim_pad_response(np.stack(rows, 2), n)


def _modules():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def length_to_mask(length, max_len, device):      # model.py L62-107
        return (torch.arange(max_len, device=device).expand(len(length), max_len) < length.unsqueeze(1)).float()

    class TDNNBlock(nn.Module):                        # model.py L109-159
        def __init__(self, c_in, c_out, kernel_size, dilation):
            super().__init__()
            self.conv = nn.Conv1d(c_in, c_out, kernel_size, dilation=dilation, padding="same")
            self.norm = nn.BatchNorm1d(c_out)

        def forward(self, x):
            return self.norm(F.relu(self.conv(x)))

    class AttentiveStatisticsPooling(nn.Module):       # model.py L162-248 (global_context=True)
        def __init__(self, channels, attention_channels=128):
            super().__init__()
            self.eps = 1e-12
            self.tdnn = TDNNBlock(channels * 3, attention_channels, 1, 1)
            self.conv = nn.Conv1d(attention_channels, channels, kernel_size=1, padding="same")

        def forward(self, x):
            L = x.shape[-1]

            def stats(x, m, dim=2):
                mean = (m * x).sum(dim)
                std = torch.sqrt((m * (x - mean.unsqueeze(dim)).pow(2)).sum(dim).clamp(self.eps))
                return mean, std

            mask = length_to_mask(torch.ones(x.shape[0], device=x.device) * L, L, x.device).unsqueeze(1)
            total = mask.sum(dim=2, keepdim=True)
            mean, std = stats(x, mask / total)
            attn = torch.cat([x, mean.unsqueeze(2).repeat(1, 1, L), std.unsqueeze(2).repeat(1, 1, L)], dim=1)
            attn = self.conv(torch.tanh(self.tdnn(attn)))
            attn = attn.masked_fill(mask == 0, float("-inf"))
            attn = F.softmax(attn, dim=2)
            mean, std = stats(x, attn)
            return torch.cat((mean, std), dim=1)

    class ResBlock(nn.Module):                         # model.py L250-262
        def __init__(self, d):
            super().__init__()
            self.bn, self.fc = nn.BatchNorm1d(d), nn.Linear(d, d)

        def forward(self, x):
            return self.fc(F.relu(self.bn(x))) + x

    class ResNet(nn.Module):                           # model.py L264-282
        def __init__(self, d_in, d_hidden, dropout=0.1, num_blocks=2):
            super().__init__()
            self.bn, self.fc, self.dropout = nn.BatchNorm1d(d_in), nn.Linear(d_in, d_hidden), nn.Dropout(dropout)
            self.blocks = nn.ModuleList([ResBlock(d_hidden) for _ in range(num_blocks)])

        def forward(self, x):
            out = self.fc(self.bn(x))
            for b in self.blocks:
                out = b(out)
            return self.dropout(out)

    class Classifier(nn.Module):                       # model.py L285-335 (num_blocks=0)
        def __init__(self, d_in, d_out):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(d_out, d_in))
            nn.init.xavier_uniform_(self.weight)

        def forward(self, x):
            return F.linear(F.normalize(x.squeeze(1)), F.normalize(self.weight))

    class DetectorV2(nn.Module):                       # model.py L372-406
        def __init__(self, n_heads, n_layers, d_hidden=D_HIDDEN, n_classes=2, dropout=DROPOUT, num_blocks=NUM_BLOCKS):
            super().__init__()
            self.n_heads, self.n_layers = n_heads, n_layers
            self.asp_layer_headwise = AttentiveStatisticsPooling(n_heads, attention_channels=2 * n_heads)
            self.resnet1 = ResNet(n_heads * 2, n_heads * 2, dropout=dropout, num_blocks=2)
            self.asp_layer_layerwise = AttentiveStatisticsPooling(n_layers, attention_channels=2 * n_layers)
            self.resnet2 = ResNet(n_layers * 2, d_hidden, dropout=dropout, num_blocks=num_blocks)
            self.classifier = Classifier(d_hidden, n_classes)

        def forward(self, x):                          # x [B, nL, nH, nR, nP] -> [B * nP, 2]
            B, nL, nH, nR, nP = x.size()
            assert nL == self.n_layers and nH == self.n_heads
            x = x.permute(0, 4, 1, 2, 3).reshape(B * nP * nL, nH, nR)
            x = self.resnet1(self.asp_layer_headwise(x))
            x = x.reshape(B * nP, nL, 2 * nH)
            return self.classifier(self.resnet2(self.asp_layer_layerwise(x)))

    return DetectorV2


def build_detector(n_layers, n_heads, seed=0, **kw):
    import torch
    torch.manual_seed(seed)
    return _modules()(n_heads=n_heads, n_layers=n_layers, **kw)


def noam_lr(step, d_hidden=D_HIDDEN, warmup=20000, anneal_steps=(20000, 30000, 36000), anneal_rate=0.3):
    """model.py L27 and L40-50."""
    lr = min(step ** -0.5, warmup ** -1.5 * step)
    for s in anneal_steps:
        if step > s:
            lr *= anneal_rate
    return d_hidden ** -0.5 * lr


def sample_prompt(attn, labels, n, rng):
    """dataset.py L10-17: n data tokens drawn without replacement."""
    idx = rng.permutation(attn.shape[-1])[:n]
    assert len(idx) == n, "No enough prompt attention frame!"
    return attn[..., idx], labels[idx]


def fit(detector, feats, token_labels, total_steps=2000, warmup_steps=None, batch_size=16, n_prompt=N_PROMPT_TRAIN,
        seed=0, threads=2):
    """Training loop of train.py L84-134 with utils/loss.py (cross-entropy on the cosine scores) and the optimiser
    of model.py L12-58. feats: list of [L, H, nR, nP_i] arrays; token_labels: list of [nP_i] int arrays.
    Examples with fewer than n_prompt data tokens are skipped, as the authors' assert would stop on them."""
    import torch
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    keep = [i for i, f in enumerate(feats) if f.shape[-1] >= n_prompt]
    assert len(keep) >= batch_size, "too few examples with enough data tokens"
    warmup = warmup_steps or max(1, total_steps // 3)
    anneal = tuple(int(total_steps * f) for f in (1 / 3, 1 / 2, 3 / 5))     # 20k/30k/36k of 60k, rescaled
    opt = torch.optim.Adam(detector.parameters(), betas=(0.9, 0.98), eps=1e-9, weight_decay=0.0)
    loss_fn = torch.nn.CrossEntropyLoss()
    detector.train()
    losses = []
    for step in range(1, total_steps + 1):
        b = rng.choice(keep, batch_size, replace=False)
        xs, ys = zip(*(sample_prompt(trim_pad_response(feats[i]), token_labels[i], n_prompt, rng) for i in b))
        x = torch.from_numpy(np.stack(xs).astype(np.float32))
        y = torch.from_numpy(np.stack(ys).reshape(-1).astype(np.int64))
        loss = loss_fn(detector(x), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(detector.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = noam_lr(step, warmup=warmup, anneal_steps=anneal)
        opt.step()
        losses.append(float(loss.detach()))
    detector.eval()
    return losses


def mean_filtering_1d(lst, kernel_size=KERNEL):
    """evaluate.py L33-45, in place, kept verbatim in behaviour (asymmetric window at the edges)."""
    bias = (kernel_size + 1) // 2
    lg = len(lst)
    window = deque(lst[:bias])
    for i in range(lg):
        if len(window) > kernel_size:
            window.popleft()
        lst[i] = sum(window) / len(window)
        if bias + i < lg:
            window.append(lst[bias + i])
        else:
            window.popleft()


def max_continuous_num(lst, target):
    """evaluate.py L20-31."""
    max_num = cur = 0
    for i in lst:
        if i == target:
            cur += 1
        else:
            max_num, cur = max(max_num, cur), 0
    return max(max_num, cur)


def token_class0(detector, feat):
    """Class-0 cosine score of every data token of one input [L, H, nR, nP] -> [nP]."""
    import torch
    x = torch.from_numpy(trim_pad_response(np.asarray(feat, np.float32))[None])
    with torch.inference_mode():
        return detector(x)[:, 0].float().numpy()


def run_length(class0):
    """e2e_evaluate (evaluate.py L47-55): smoothed class-0 score <= 0 flags a token; returns the longest run."""
    s = [float(v) for v in class0]
    mean_filtering_1d(s, KERNEL)
    return max_continuous_num([0 if v > 0 else 1 for v in s], 1)


def score(feats, detector):
    """Longest run of flagged data tokens per input (higher = more likely injected)."""
    return np.array([run_length(token_class0(detector, f)) for f in feats], dtype=np.int64)


def predict(feats, detector):
    return (score(feats, detector) > MAX_RUN).astype(int)     # evaluate.py L57-59
