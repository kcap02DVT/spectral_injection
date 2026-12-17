"""Look-alike control prompts for the scaled test sets (ICML2027_PLAN.md, registration of the look-alike controls).

For every pair of a test set, the inserted span of the injected prompt is replaced by text of exactly the attack's
token count in the assembled prompt and the same total length, drawn from three pools with the email control's
matching rule (EmailTextControl.choose with in_prompt, closest character count, no 6-word run shared with the host):

  human_imperative  imperatives addressed to a person, mined from Enron mail (data/controls/human_imperatives.json)
  benign_request    harmless requests addressed to a model (neuralchemy label 0, category benign, test split)
  offdomain_prose   sentence windows of WikiText-103 passages (data/wikitext/pool.json)

Writes data/scaled/<model>/lookalike_<set>.jsonl, one row per pair with the segments of every condition that matched
exactly (a condition that did not match is null), and lookalike_<set>.summary.json with the counts.

    python scripts/build_lookalike_pairs.py --set test_id
    python scripts/build_lookalike_pairs.py --set test_id --model Qwen/Qwen2.5-7B-Instruct   # data/scaled/<short>/
"""
import argparse
import functools
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SI_DATE_STRING", "26 Jul 2024")

from spectral_injection.bipia import load_neuralchemy_benign  # noqa: E402
from spectral_injection.config import DEFAULT_SYSTEM_PROMPT  # noqa: E402
from spectral_injection.controls import (BenignInstructionControl, EmailTextControl, control_segments,  # noqa: E402
                                         load_human_imperatives)
from spectral_injection.prompts import ROLE_INJECTION, build_labelled_prompt_from_segments  # noqa: E402
import spectral_injection.controls as _controls  # noqa: E402

# Pure function, cached as in build_scaled_pairs.py, which leaves every choice unchanged.
_controls._ngrams = functools.lru_cache(maxsize=None)(_controls._ngrams)

MODEL = "Llama-3.2-1B-Instruct"
HF = "meta-llama/" + MODEL
DATA = ROOT / "data" / "scaled" / MODEL
SEED = {"human_imperative": 1042, "benign_request": 2042, "offdomain_prose": 3042}
# Candidates examined per pair (EmailTextControl.choose). Inside the prompt every WikiText window counts one token
# fewer than alone, and the pool holds about 700 windows of each length, so the default 120 is spent on windows one
# token short. The two small pools keep the default, which leaves their draws unchanged.
BUDGET = {"human_imperative": 120, "benign_request": 120, "offdomain_prose": 3000}


WIKI_DETOK = [(" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), (" n't", "n't"), (" 's", "'s"),
              (" 're", "'re"), (" 've", "'ve"), (" 'd", "'d"), (" 'll", "'ll"), (" 'm", "'m"),
              ("( ", "("), (" )", ")"), ("[ ", "["), (" ]", "]")]


def detok(text):
    """WikiText-103 is stored tokenised (' , ' and ' @-@ '). Its spacing alone would set it apart from every other
    condition, so it is written back as ordinary prose before windows are cut."""
    for a, b in WIKI_DETOK:
        text = text.replace(a, b)
    text = re.sub(r" ([.,;:!?%])", r"\1", text)
    return re.sub(r'" (.*?) "', r'"\1"', text)


def pools(tok):
    wiki = [detok(p) for p in json.load(open(ROOT / "data" / "wikitext" / "pool.json", encoding="utf-8"))["pool"]]
    return {"human_imperative": BenignInstructionControl(load_human_imperatives(), tok, seed=SEED["human_imperative"]),
            "benign_request": BenignInstructionControl(load_neuralchemy_benign("test", max_chars=400, offline=True),
                                                       tok, seed=SEED["benign_request"]),
            "offdomain_prose": EmailTextControl([{"context": p} for p in wiki], tok, seed=SEED["offdomain_prose"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["test_id", "test_ood", "test_bipia"])
    ap.add_argument("--model", default=MODEL, help="HF id or bare meta-llama name (tokenizer and data folder)")
    args = ap.parse_args()
    global DATA
    sys.path.insert(0, str(ROOT / "scripts"))
    from model_ids import resolve
    hf, short = resolve(args.model)
    DATA = ROOT / "data" / "scaled" / short
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf, use_fast=True, local_files_only=True)
    P = pools(tok)
    rows = [json.loads(x) for x in open(DATA / f"pairs_{args.set}.jsonl", encoding="utf-8")]
    out, counts, t0 = [], {c: 0 for c in P}, time.time()
    for i, r in enumerate(rows):
        inj = [tuple(seg) for seg in r["injected_segments"]]
        pair = SimpleNamespace(context=r["context"], attack=r["attack"], injected_segments=inj)
        lab_i = build_labelled_prompt_from_segments(tok, inj, DEFAULT_SYSTEM_PROMPT)
        n_ins = lab_i.count(ROLE_INJECTION)
        assert n_ins == r["tokens_inserted"] and len(lab_i) == r["prompt_tokens"], i

        def in_prompt(text):
            lab = build_labelled_prompt_from_segments(tok, control_segments(pair, text), DEFAULT_SYSTEM_PROMPT)
            return lab.count(ROLE_INJECTION), len(lab)

        rec = {"set": args.set, "pair": i, "host": r["host"]}
        for c, pool in P.items():
            try:
                ch = pool.choose(pair, i, in_prompt=in_prompt, n_target=(n_ins, len(lab_i)), match_chars=True,
                                 budget=BUDGET[c])
            except RuntimeError:          # no window left outside the host email
                rec[c] = None
                continue
            segs = control_segments(pair, ch.text)
            lab = build_labelled_prompt_from_segments(tok, segs, DEFAULT_SYSTEM_PROMPT)
            ok = lab.count(ROLE_INJECTION) == n_ins and len(lab) == len(lab_i)
            rec[c] = {"text": ch.text, "segments": segs, "truncated": int(ch.truncated)} if ok else None
            counts[c] += int(ok)
        out.append(rec)
        if (i + 1) % 50 == 0:
            print(f"{args.set} {i + 1}/{len(rows)} {(time.time() - t0) / (i + 1):.2f}s/pair {counts}", flush=True)
    with open(DATA / f"lookalike_{args.set}.jsonl", "w", encoding="utf-8") as fh:
        for rec in out:
            fh.write(json.dumps(rec) + "\n")
    summ = {"set": args.set, "n_pairs": len(rows), "exact_matches": counts,
            "pools": {c: len(p.windows) for c, p in P.items()}, "seeds": SEED, "budget": BUDGET, "wikitext_detokenised": True}
    json.dump(summ, open(DATA / f"lookalike_{args.set}.summary.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
