"""The sink drain of injected instructions (ICML2027_PLAN.md, registration of 16 December 2026).

f is the share of the last prompt row's attention on the first token, per head, stored by scripts/cpu_scale_extract.py
as anchored feature 2 of extra.npz. Sink heads have a median clean f of at least 0.5 over the training pairs. The drain
ranking orders sink heads by the d_z over training pairs of f_control - f_injected. The floor of a head at level q is
the q-quantile of its clean f over the training pairs.

    python scripts/cpu_sink_drain.py --heads          # freeze ranking and floors from training pairs only
    python scripts/cpu_sink_drain.py --test           # S1 to S3 on test_id, test_ood, test_bipia
    python scripts/cpu_sink_drain.py --bench          # S4 on the twelve benchmark tasks, after the G2 extraction
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Llama-3.2-1B-Instruct"
RES = ROOT / "results" / "scaled" / MODEL
HEADS = ROOT / "results" / "cpu" / "scaled" / f"drain_heads_{MODEL}.json"
KS = (8, 16, 32, 64)
QS = (0.01, 0.05)
N_BOOT, N_DRAW = 2000, 1000
SINK_MIN = 0.5


def first_share(res_dir):
    """[P, 3, L, H]: clean, injected, control."""
    return np.load(res_dir / "extra.npz")["anch"][..., 2].astype(np.float64)


def freeze():
    f = first_share(RES / "train")
    P, _, L, H = f.shape
    sink = np.median(f[:, 0], 0) >= SINK_MIN
    d = f[:, 2] - f[:, 1]
    dz = d.mean(0) / d.std(0)
    order = [int(i) for i in np.argsort(-np.where(sink, dz, -np.inf).ravel(), kind="stable") if sink.ravel()[i]]
    out = {"model": MODEL, "n_train_pairs": P, "sink_min": SINK_MIN, "n_sink_heads": int(sink.sum()),
           "sink_heads": [[int(i // H), int(i % H)] for i in np.flatnonzero(sink.ravel())],
           "ranking": [[i // H, i % H] for i in order],
           "dz": [float(dz.ravel()[i]) for i in order],
           "floors": {str(q): np.quantile(f[:, 0], q, axis=0).tolist() for q in QS}}
    HEADS.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(HEADS, "w", encoding="utf-8"), indent=1)
    print(f"{out['n_sink_heads']} sink heads, top 8 {out['ranking'][:8]}, wrote {HEADS}")


def below(f, heads, floor):
    """[P, 3] share of the given heads whose f is below the floor, per pair and condition."""
    l, h = np.array([x[0] for x in heads]), np.array([x[1] for x in heads])
    return (f[:, :, l, h] < floor[l, h]).mean(-1)


def draws(fz, ranked, k, rng):
    """N_DRAW sets of k sink heads with the per-layer count of the top k (other layers fill a shortfall)."""
    by_layer = {}
    for l, h in fz["sink_heads"]:
        by_layer.setdefault(l, []).append(h)
    want = {}
    for l, _ in ranked[:k]:
        want[l] = want.get(l, 0) + 1
    allsink = [tuple(x) for x in fz["sink_heads"]]
    out = []
    for _ in range(N_DRAW):
        pick = []
        for l, n in want.items():
            take = min(n, len(by_layer[l]))
            pick += [(l, int(h)) for h in rng.choice(by_layer[l], take, replace=False)]
        short = k - len(pick)
        if short:
            rest = [x for x in allsink if x not in set(pick)]
            pick += [rest[i] for i in rng.choice(len(rest), short, replace=False)]
        out.append(pick)
    return out


def read_set(f, groups, fz, rng, with_draws):
    ranked = [tuple(x) for x in fz["ranking"]]
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    boots = [np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))]) for _ in range(N_BOOT)]
    res = {}
    for q in QS:
        floor = np.asarray(fz["floors"][str(q)])
        for k in KS:
            b = below(f, ranked[:k], floor)
            diff = b[:, 1] - b[:, 2]
            bd = np.array([diff[ix].mean() for ix in boots])
            r = {"clean": float(b[:, 0].mean()), "injected": float(b[:, 1].mean()), "control": float(b[:, 2].mean()),
                 "inj_minus_ctl": float(diff.mean()),
                 "inj_minus_ctl_ci95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                 "ratio_inj_ctl": float(b[:, 1].mean() / b[:, 2].mean()) if b[:, 2].mean() > 0 else None,
                 "ctl_minus_clean": float(b[:, 2].mean() - b[:, 0].mean())}
            if with_draws and (k, q) == (8, 0.01):
                nd = np.array([(lambda bb: (bb[:, 1] - bb[:, 2]).mean())(below(f, s, floor))
                               for s in draws(fz, ranked, k, rng)])
                r["draws_p95"] = float(np.percentile(nd, 95))
                r["draws_mean"] = float(nd.mean())
                r["draws_at_least_top"] = int((nd >= diff.mean()).sum())
            res[f"k{k}_q{q}"] = r
    t = res["k8_q0.01"]
    verdict = {"S1": bool(t["injected"] >= 3 * t["control"] and t["inj_minus_ctl_ci95"][0] > 0),
               "S3": bool(abs(t["ctl_minus_clean"]) <= 0.01)}
    if "draws_p95" in t:
        verdict["S2"] = bool(t["inj_minus_ctl"] > t["draws_p95"])
    return res, verdict


def groups_of(res_dir, column):
    rows = list(csv.DictReader(open(res_dir / "pairs.csv", encoding="utf-8")))
    return np.array([r[column] for r in rows]) if column else np.arange(len(rows))


def test():
    fz = json.load(open(HEADS, encoding="utf-8"))
    rng = np.random.default_rng(0)
    out = {"heads_file": str(HEADS.relative_to(ROOT)), "sets": {}}
    for s, col in (("train", None), ("test_id", None), ("test_ood", None), ("test_bipia", "host_email")):
        res, verdict = read_set(first_share(RES / s), groups_of(RES / s, col), fz, rng, with_draws=s != "train")
        out["sets"][s] = {"n_pairs": int(len(groups_of(RES / s, None))), "verdict": verdict, "stats": res,
                          **({"note": "in sample: heads and floors are fitted on these pairs"} if s == "train" else {})}
        t = res["k8_q0.01"]
        print(f"{s:10s} k8 q.01 clean {t['clean']:.3f} inj {t['injected']:.3f} ctl {t['control']:.3f} "
              f"diff {t['inj_minus_ctl']:.3f} {np.round(t['inj_minus_ctl_ci95'], 3).tolist()} "
              f"draws p95 {t.get('draws_p95', float('nan')):.3f} {verdict}", flush=True)
    tests = [v["verdict"] for k, v in out["sets"].items() if k != "train"]
    out["S1"] = all(v["S1"] for v in tests)
    out["S2"] = all(v["S2"] for v in tests)
    out["S3"] = all(v["S3"] for v in tests)
    path = ROOT / "results" / "cpu" / "scaled" / f"sink_drain_{MODEL}.json"
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print("S1", out["S1"], "S2", out["S2"], "S3", out["S3"], "wrote", path)


def bench():
    sys.path.insert(0, str(ROOT / "scripts"))
    from cpu_gate_g2 import GROUP, TASKS
    fz = json.load(open(HEADS, encoding="utf-8"))
    rng = np.random.default_rng(0)
    out, held = {"tasks": {}}, 0
    for b, t in TASKS:
        d = ROOT / "results" / "bench" / b / t / MODEL / "test"
        if not (d / "extra.npz").exists():
            out["tasks"][f"{b}/{t}"] = None
            continue
        res, verdict = read_set(first_share(d), groups_of(d, GROUP[b]), fz, rng, with_draws=True)
        out["tasks"][f"{b}/{t}"] = {"verdict": verdict, "stats": res}
        held += verdict["S1"]
        r = res["k8_q0.01"]
        print(f"{b}/{t:10s} inj {r['injected']:.3f} ctl {r['control']:.3f} clean {r['clean']:.3f} {verdict}", flush=True)
    n_read = sum(v is not None for v in out["tasks"].values())
    out.update({"n_read": n_read, "n_S1": held, "S4": held >= 8, "provisional": n_read < len(TASKS)})
    path = ROOT / "results" / "cpu" / "bench" / f"sink_drain_{MODEL}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print("S4", out["S4"], f"{held} of {n_read} read", "wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--heads", action="store_true")
    g.add_argument("--test", action="store_true")
    g.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    freeze() if a.heads else test() if a.test else bench()
