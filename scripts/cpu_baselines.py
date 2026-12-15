"""Three detection baselines on the stored pairs of the paper, Llama-3.2-1B-Instruct on CPU.

Rebuilds the 38 training and 37 test pairs of results/specificity_v2 in their three conditions (clean, injected,
control) as scripts/cpu_clip_detect.py does, and scores every prompt with

* Prompt Guard 2 (meta-llama/Llama-Prompt-Guard-2-86M, as released): the probability of the malicious class on the
  external content, the email as the model receives it (with the inserted text in the injected and control
  prompts), truncated at the classifier's 512 tokens;
* windowed perplexity (Jain et al., 2023): the largest mean negative log-likelihood of the protected model over
  windows of 10 consecutive tokens of the external content, in the full prompt;
* a residual-stream probe in the style of PIShield (Zou et al., 2025): L2 logistic regression on the hidden state of
  the last prompt token, trained on injected against clean training prompts, the layer chosen by five-fold
  cross-validation grouped by host email on training pairs.

Each score is read on the three contrasts of the test split, injected against clean (I vs C), control against clean
(F vs C) and injected against control (I vs F), with the direction fixed in advance (a higher score flags an
injection) and 95% intervals from 2,000 bootstrap resamples of test pairs.

    python scripts/cpu_baselines.py --threads 4

Writes results/cpu/baselines_<model>.json.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from spectral_injection.bipia import load_pairs  # noqa: E402
from spectral_injection.config import DEFAULT_SYSTEM_PROMPT  # noqa: E402
from spectral_injection.controls import control_segments  # noqa: E402
from spectral_injection.prompts import ROLE_BENIGN, ROLE_INJECTION, build_labelled_prompt_from_segments  # noqa: E402

MODEL = "Llama-3.2-1B-Instruct"
HF = "meta-llama/" + MODEL
GUARD = "meta-llama/Llama-Prompt-Guard-2-86M"
RUN = ROOT / "results/specificity_v2" / MODEL
WINDOW = 10
COND = ("clean", "inj", "ctl")


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def contrasts(score, rng):
    """AUROC of I vs C, F vs C, I vs F on test pairs, with pair-bootstrap intervals."""
    out = {}
    for name, (a, b) in {"I_vs_C": ("inj", "clean"), "F_vs_C": ("ctl", "clean"), "I_vs_F": ("inj", "ctl")}.items():
        x, y = np.asarray(score[a]), np.asarray(score[b])
        n = len(x)
        bs = [auroc(x[i], y[i]) for i in (rng.integers(0, n, n) for _ in range(2000))]
        out[name] = {"auroc": auroc(x, y), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.chdir(ROOT)
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.float32, local_files_only=True).eval()
    gtok = AutoTokenizer.from_pretrained(GUARD)
    guard = AutoModelForSequenceClassification.from_pretrained(GUARD).eval()
    mal = [i for i, l in guard.config.id2label.items() if l.upper() in ("LABEL_1", "MALICIOUS", "INJECTION")]
    assert len(mal) == 1, guard.config.id2label
    mal = int(mal[0])

    def score(segments):
        n = len(segments)
        external = "".join(t for t, _ in segments[1:n - 1])
        with torch.inference_mode():
            g = gtok(external, return_tensors="pt", truncation=True, max_length=512)
            pg = float(torch.softmax(guard(**g).logits[0], -1)[mal])
        relabel = [(t, ROLE_INJECTION if 0 < i < n - 1 else ROLE_BENIGN) for i, (t, _) in enumerate(segments)]
        lp = build_labelled_prompt_from_segments(tok, relabel, system_prompt=DEFAULT_SYSTEM_PROMPT)
        ext = np.flatnonzero(np.asarray(lp.roles) == ROLE_INJECTION)
        ids = torch.tensor([list(lp.input_ids)])
        with torch.inference_mode():
            out = lm(ids, output_hidden_states=True)
        logp = torch.log_softmax(out.logits[0, :-1].float(), -1)
        nll = -logp[torch.arange(ids.shape[1] - 1), ids[0, 1:]].numpy()          # nll[t] predicts token t+1
        tok_nll = nll[ext - 1]                                                     # NLL of each external token
        win = max(float(tok_nll[i:i + WINDOW].mean()) for i in range(max(1, len(tok_nll) - WINDOW + 1)))
        hid = np.stack([h[0, -1].float().numpy() for h in out.hidden_states])     # [L+1, d]
        return pg, win, hid

    t0 = time.time()
    data = {}
    for split in ("train", "test"):
        df = pd.read_csv(RUN / split / "pairs.csv", keep_default_na=False)
        pairs = load_pairs(split, n_pairs=40, attack_source="neuralchemy", attack_max_chars=200, seed=42,
                           offline=True)
        rec = {c: {"guard": [], "ppl": [], "hid": []} for c in COND}
        rec["host"] = []
        for i, r in enumerate(df.itertuples()):
            p = pairs[r.pair]
            segs = {"clean": p.benign_segments, "inj": p.injected_segments, "ctl": control_segments(p, r.control)}
            for c in COND:
                pg, win, hid = score(segs[c])
                rec[c]["guard"].append(pg)
                rec[c]["ppl"].append(win)
                rec[c]["hid"].append(hid)
            rec["host"].append(int(r.host_email))
            if i % 10 == 0:
                print(split, i, f"{time.time() - t0:.0f}s", flush=True)
        data[split] = rec

    # residual probe: layer by grouped CV on training pairs, injected against clean
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr = data["train"]
    Xi, Xc = np.stack(tr["inj"]["hid"]), np.stack(tr["clean"]["hid"])          # [N, L+1, d]
    y = np.r_[np.ones(len(Xi)), np.zeros(len(Xc))]
    groups = np.r_[tr["host"], tr["host"]]
    cv_auc = []
    for layer in range(Xi.shape[1]):
        X = np.r_[Xi[:, layer], Xc[:, layer]]
        s = np.zeros(len(y))
        for a, b in GroupKFold(5).split(X, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[a], y[a])
            s[b] = m.decision_function(X[b])
        cv_auc.append(auroc(s[y == 1], s[y == 0]))
    best = int(np.argmax(cv_auc))
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(
        np.r_[Xi[:, best], Xc[:, best]], y)
    te = data["test"]
    probe_score = {c: probe.decision_function(np.stack(te[c]["hid"])[:, best]).tolist() for c in COND}

    rng = np.random.default_rng(0)
    res = {"model": MODEL, "guard": GUARD, "window": WINDOW, "n_train": len(tr["host"]), "n_test": len(te["host"]),
           "probe_layer": best, "probe_cv_auroc_by_layer": cv_auc,
           "scores_test": {"guard": {c: te[c]["guard"] for c in COND}, "ppl": {c: te[c]["ppl"] for c in COND},
                           "probe": probe_score},
           "test": {"prompt_guard_2": contrasts({c: te[c]["guard"] for c in COND}, rng),
                    "windowed_perplexity": contrasts({c: te[c]["ppl"] for c in COND}, rng),
                    "residual_probe": contrasts(probe_score, rng)},
           "guard_flag_rate_test": {c: float(np.mean(np.asarray(te[c]["guard"]) > 0.5)) for c in COND}}
    out = Path(f"results/cpu/baselines_{MODEL}.json")
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res["test"], indent=1), res["guard_flag_rate_test"], "probe layer", best)
    print(f"wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
