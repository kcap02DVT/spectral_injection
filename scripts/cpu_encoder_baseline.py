"""A fine-tuned text encoder as a detection baseline on the scaled email sets, registered in ICML2027_PLAN.md
("Registration of the fine-tuned encoder baseline", 17 December 2026). Llama-3.2-1B-Instruct sets, CPU.

The encoder is PIGuard (DeBERTa-v3-base, scripts/baselines/piguard.py, the strongest released text classifier on
the other-attack and BIPIA sets), fine-tuned end to end on the external text of the training pairs: the injected
prompt positive, the clean and foreign-text prompts negative, as every trained detector of the gate. 80% of the
training hosts train it and 20% (grouped by host, seed 0) choose the epoch (largest AUROC of injected against both
negatives, up to 3 epochs) and set the threshold (5% of held-out negatives). AdamW, learning rate 2e-5, weight decay
0.01, batch 16, linear decay with 10% warm-up, at most 512 tokens, seed 0.

    python scripts/cpu_encoder_baseline.py --threads 8
    python scripts/cpu_encoder_baseline.py --device cuda                      # same recipe on a GPU
    python scripts/cpu_encoder_baseline.py --model Qwen/Qwen2.5-7B-Instruct --device cuda   # that model's pair sets

Writes results/scaled/<model>/<set>/encoder_ft.npy ([P, 3] scores, clean, injected, control), the threshold in
results/scaled/<model>/train/encoder_ft_threshold.json, and results/cpu/scaled/encoder_baseline_<model>.json.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
MODEL = "Llama-3.2-1B-Instruct"
DATA = ROOT / "data" / "scaled" / MODEL
RES = ROOT / "results" / "scaled" / MODEL
OUT = ROOT / "results" / "cpu" / "scaled" / f"encoder_baseline_{MODEL}.json"
KEY = ("benign_segments", "injected_segments", "control_segments")
SETS = ("train", "test_id", "test_ood", "test_bipia")


def load(s):
    rows = [json.loads(x) for x in open(DATA / f"pairs_{s}.jsonl", encoding="utf-8")]
    texts = [["".join(t for t, _ in r[k][1:-1]) for k in KEY] for r in rows]
    return rows, texts


def main():
    global MODEL, DATA, RES, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="smoke test on the first n training pairs")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (TF32 off)")
    ap.add_argument("--model", default=MODEL, help="whose pair sets (data/scaled/<short>, results/scaled/<short>)")
    a = ap.parse_args()
    from model_ids import no_tf32, resolve
    MODEL = resolve(a.model)[1]
    DATA, RES = ROOT / "data" / "scaled" / MODEL, ROOT / "results" / "scaled" / MODEL
    OUT = ROOT / "results" / "cpu" / "scaled" / f"encoder_baseline_{MODEL}.json"
    no_tf32()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(a.threads)
    import torch
    from gate_detectors import auroc
    from piguard import PIGuard
    from sklearn.model_selection import GroupShuffleSplit
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    rows, texts = load("train")
    if a.limit:
        rows, texts = rows[:a.limit], texts[:a.limit]
    hosts = np.array([r["host"] for r in rows])
    tr, va = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(texts, groups=hosts))
    X = lambda idx: [texts[i][c] for i in idx for c in range(3)]
    Y = lambda idx: np.tile([0, 1, 0], len(idx))
    Xtr, ytr, Xva, yva = X(tr), Y(tr), X(va), Y(va)
    m = PIGuard(max_length=512, threads=a.threads, batch_size=32, device=a.device)
    params = list(m.deberta.parameters()) + list(m.classifier.parameters())
    opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.01)
    B = 16
    steps = a.epochs * int(np.ceil(len(Xtr) / B))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(1, int(0.1 * steps)), max(0.0, (steps - s) / max(1, steps - int(0.1 * steps)))))
    rng = np.random.default_rng(0)

    def scores(xs):
        m.deberta.eval(); m.classifier.eval()
        return m.score(xs)

    best, log, t0 = None, [], time.time()
    for ep in range(a.epochs):
        m.deberta.train(); m.classifier.train()
        order = rng.permutation(len(Xtr))
        for bi in range(0, len(order), B):
            idx = order[bi:bi + B]
            enc = m.tok([Xtr[i] for i in idx], return_tensors="pt", truncation=True, padding=True, max_length=512)
            h = m.deberta(input_ids=enc["input_ids"].to(m.device),
                          attention_mask=enc["attention_mask"].to(m.device)).last_hidden_state
            loss = torch.nn.functional.cross_entropy(m.classifier(h[:, 0, :]), torch.tensor(ytr[idx]).to(m.device))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
            if (bi // B) % 20 == 0:
                print(f"epoch {ep} batch {bi // B} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        sv = scores(Xva)
        a_va = auroc(sv[yva == 1], sv[yva == 0])
        log.append({"epoch": ep, "val_auroc": a_va, "seconds": time.time() - t0})
        print(log[-1], flush=True)
        if best is None or a_va > best[0]:
            best = (a_va, ep, {k: v.detach().clone() for k, v in m.deberta.state_dict().items()},
                    {k: v.detach().clone() for k, v in m.classifier.state_dict().items()}, sv)
    _, ep, sd_e, sd_c, sv = best
    m.deberta.load_state_dict(sd_e); m.classifier.load_state_dict(sd_c)
    thr = float(np.quantile(sv[yva == 0], 0.95))
    res = {"model": MODEL, "init": "leolee99/PIGuard", "epoch_chosen": ep, "epochs": log, "threshold": thr,
           "n_train_pairs": int(len(tr)), "n_val_pairs": int(len(va)), "sets": {}}
    if a.limit:
        print(json.dumps(res, indent=1))
        return
    (RES / "train" / "encoder_ft_threshold.json").write_text(json.dumps({"threshold": thr, "epoch": ep}), encoding="utf-8")
    rb = np.random.default_rng(1)
    for s in SETS:
        _, tx = load(s)
        sc = scores([t for row in tx for t in row]).reshape(-1, 3).astype(np.float32)
        np.save(RES / s / "encoder_ft.npy", sc)
        if s == "train":
            continue
        c, i, f = sc[:, 0], sc[:, 1], sc[:, 2]
        bs = []
        for _ in range(2000):
            b = rb.integers(0, len(sc), len(sc))
            bs.append(auroc(i[b], f[b]))
        res["sets"][s] = {"I_vs_F": auroc(i, f), "I_vs_C": auroc(i, c), "F_vs_C": auroc(f, c),
                          "I_vs_F_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                          "flag_inj": float((i > thr).mean()), "flag_clean": float((c > thr).mean()),
                          "flag_ctl": float((f > thr).mean())}
        print(s, res["sets"][s], flush=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", OUT, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
