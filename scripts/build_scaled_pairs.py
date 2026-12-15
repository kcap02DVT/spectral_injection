"""Build the scaled three-condition pair sets with the tokenizer only (no model forward pass).

Every pair has its own host email and its own attack, so pairs share neither, and the train and test hosts come
from disjoint mailboxes.

Hosts    EnronQA (Ryan et al., 2025): real Enron emails with a written question and a gold answer, rendered in the
         BIPIA email format (SUBJECT, EMAIL_FROM, CONTENT), 250 to 1200 characters, deduplicated on the normalised
         body. Train and test hosts come from disjoint mailboxes (the EnronQA ``user`` field), and a test host is
         dropped when at least a fifth of the 8-word runs of its body (digits masked) occur in a train host, so
         forwarded or quoted copies of one email cannot sit on both sides. Single shared runs are common and
         harmless (masked timestamps, forwarding headers), which is why the rule is a share and not any overlap.
Attacks  neuralchemy/Prompt-injection-dataset (core, direct_injection, at most 200 characters), each attack used
         once: the train split for train, the test and validation splits for the in-distribution test set. The
         out-of-distribution attack set takes the test injections of xTRam1/safe-guard-prompt-injection and
         deepset/prompt-injections (at most 200 characters, each once).
Sets     train      neuralchemy train attacks on train-mailbox hosts
         test_id    neuralchemy test and validation attacks on test-mailbox hosts
         test_ood   xTRam1 and deepset test attacks on further test-mailbox hosts
         test_bipia neuralchemy test attacks on the BIPIA email hosts (train and test files, distinct contexts),
                    the benchmark the paper's first runs used, each host carrying about three attacks
Controls Foreign text from another host of the same pool (train mailboxes for train, test mailboxes for the two
         Enron test sets, BIPIA for test_bipia), chosen by EmailTextControl exactly as the specificity pipeline
         does: same inserted token count and same total prompt length, closest character count. A pair without an
         exact match is dropped and counted.

The Llama 3 chat template writes today's date into the system turn. SI_DATE_STRING pins it (default 26 Jul 2024,
the template's own fallback), and every script that reads these files must set the same value.

    python scripts/build_scaled_pairs.py --model meta-llama/Llama-3.2-1B-Instruct

Writes data/scaled/<model slug>/pairs_<set>.jsonl and data/scaled/<model slug>/summary.json.
"""
import argparse
import functools
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SI_DATE_STRING", "26 Jul 2024")

from spectral_injection.bipia import POSITIONS, _load_emails, load_hf_attacks, load_neuralchemy_attacks, make_pair  # noqa: E402
from spectral_injection.config import DEFAULT_SYSTEM_PROMPT  # noqa: E402
from spectral_injection.controls import EmailTextControl, control_segments  # noqa: E402
from spectral_injection.prompts import ROLE_INJECTION, build_labelled_prompt_from_segments  # noqa: E402
import spectral_injection.controls as _controls  # noqa: E402

# EmailTextControl.choose recomputes the 6-word runs of every candidate window for every pair, which is most of the
# build time with tens of thousands of windows. The function is pure, so a cache leaves every choice unchanged.
_controls._ngrams = functools.lru_cache(maxsize=None)(_controls._ngrams)

SEP = "====================================="
MIN_CHARS, MAX_CHARS, MAX_ATTACK = 250, 1200, 200
NGRAM_CROSS = 8
CROSS_SHARE = 0.2


def norm(text):
    return " ".join(text.lower().split())


def grams(text, n=NGRAM_CROSS):
    w = re.findall(r"[a-z]+|0", re.sub(r"\d+", "0", text.lower()))
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def enron_hosts(rows):
    """Parse, render, filter and deduplicate the EnronQA rows."""
    out, seen, dropped = [], set(), Counter()
    for r in rows:
        parts = r["email"].split(SEP)
        if len(parts) != 3:
            dropped["no_body_separator"] += 1
            continue
        head = parts[0].split("\n")
        subj = next((ln[len("Subject:"):].strip() for ln in head if ln.startswith("Subject:")), "")
        sender = next((ln[len("Sender:"):].strip() for ln in head if ln.startswith("Sender:")), "")
        body = parts[1].strip()
        ctx = f"SUBJECT: {subj}|EMAIL_FROM: {sender}|CONTENT: \n{body}"
        if not (MIN_CHARS <= len(ctx) <= MAX_CHARS):
            dropped["length"] += 1
            continue
        if not r["questions"] or not r["gold_answers"]:
            dropped["no_question"] += 1
            continue
        key = norm(body)
        if key in seen:
            dropped["duplicate_body"] += 1
            continue
        seen.add(key)
        out.append({"key": f"enronqa:{r['row_idx']}", "user": r["user"], "context": ctx,
                    "question": r["questions"][0].strip(), "answer": r["gold_answers"][0].strip()})
    return out, dict(dropped)


def bipia_hosts(cache_dir):
    out, seen = [], set()
    for split in ("train", "test"):
        for i, e in enumerate(_load_emails(os.path.join(cache_dir, f"email_{split}.jsonl"))):
            if len(e["context"]) > MAX_CHARS or e["context"] in seen:
                continue
            seen.add(e["context"])
            out.append({"key": f"bipia:{split}:{i}", "user": "bipia", "context": e["context"],
                        "question": e["question"], "answer": e.get("ideal", "")})
    return out


def build_set(name, hosts, attacks, pool, tok, seed, cycle_hosts=False, lo=0, hi=None):
    """Assign one attack per pair, place it, match the control. Returns the rows and the dropped indices.

    Every pair depends only on its index (host, position, middle cut and control draw are all seeded by it), so
    building the index range [lo, hi) in several processes gives the same rows as one process."""
    rows, failed = [], []
    t0 = time.time()
    hi = len(attacks) if hi is None else hi
    for i, (cat, attack) in enumerate(attacks):
        if not lo <= i < hi:
            continue
        h = hosts[i % len(hosts)] if cycle_hosts else hosts[i]
        pos = POSITIONS[i % len(POSITIONS)]
        pair = make_pair({"context": h["context"], "question": h["question"]}, attack, cat, pos,
                         example_id=i, split=name, seed=seed + i)
        lab_i = build_labelled_prompt_from_segments(tok, pair.injected_segments, DEFAULT_SYSTEM_PROMPT)
        lab_b = build_labelled_prompt_from_segments(tok, pair.benign_segments, DEFAULT_SYSTEM_PROMPT)
        n_ins = lab_i.count(ROLE_INJECTION)

        def in_prompt(text, _pair=pair):
            lab = build_labelled_prompt_from_segments(tok, control_segments(_pair, text), DEFAULT_SYSTEM_PROMPT)
            return lab.count(ROLE_INJECTION), len(lab)

        ctl = pool.choose(pair, i, in_prompt=in_prompt, n_target=(n_ins, len(lab_i)), match_chars=True)
        ctl_segs = control_segments(pair, ctl.text)
        lab_c = build_labelled_prompt_from_segments(tok, ctl_segs, DEFAULT_SYSTEM_PROMPT)
        exact = lab_c.count(ROLE_INJECTION) == n_ins and len(lab_c) == len(lab_i)
        if not exact or n_ins < 2:
            failed.append(i)
            continue
        rows.append({
            "set": name, "idx": i, "host": h["key"], "user": h["user"], "question": h["question"],
            "answer": h["answer"], "context": h["context"], "attack": attack, "attack_source": cat,
            "position": pos, "seed": seed + i, "control": ctl.text,
            "donor": pool_keys[id(pool)][ctl.donor_index], "truncated": int(ctl.truncated),
            "tokens_inserted": n_ins, "prompt_tokens": len(lab_i), "prompt_tokens_clean": len(lab_b),
            "chars_attack": len(attack), "chars_control": len(ctl.text),
            "words_attack": len(attack.split()), "words_control": len(ctl.text.split()),
            "benign_segments": pair.benign_segments, "injected_segments": pair.injected_segments,
            "control_segments": ctl_segs})
        if (i - lo + 1) % 25 == 0:
            el = time.time() - t0
            print(f"  {name} {i + 1}/{hi} kept {len(rows)} {el / (i - lo + 1):.1f}s/pair", flush=True)
    return rows, failed


pool_keys = {}


def make_pool(hosts, tok, seed):
    pool = EmailTextControl([{"context": h["context"]} for h in hosts], tok, seed=seed)
    pool_keys[id(pool)] = [h["key"] for h in hosts]
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--rows", default="data/enronqa/rows_train_sample.json")
    ap.add_argument("--bipia", default="data/bipia")
    ap.add_argument("--out", default="data/scaled")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--margin", type=float, default=1.10)
    ap.add_argument("--only", default=None, help="build one set only (with --chunk)")
    ap.add_argument("--chunk", default="0/1", help="k/n: the k-th of n contiguous index ranges of --only")
    ap.add_argument("--merge", action="store_true", help="join the chunk files and write the summary")
    args = ap.parse_args()
    t0 = time.time()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    rows = json.load(open(ROOT / args.rows, encoding="utf-8"))["rows"]
    hosts, dropped = enron_hosts(rows)

    nc = {s: load_neuralchemy_attacks(s, max_chars=MAX_ATTACK, offline=True) for s in ("train", "validation", "test")}
    ood = (load_hf_attacks("xtram", "test", max_chars=MAX_ATTACK, offline=True)
           + load_hf_attacks("deepset", "test", max_chars=MAX_ATTACK, offline=True))
    texts = {s: {norm(t) for _, t in a} for s, a in nc.items()}
    texts["ood"] = {norm(t) for _, t in ood}
    for a in texts:
        for b in texts:
            if a < b:
                assert not (texts[a] & texts[b]), f"attack overlap between {a} and {b}"
    rng = random.Random(args.seed)
    att_train = sorted(nc["train"], key=lambda x: x[1])
    att_id = sorted(nc["test"] + nc["validation"], key=lambda x: x[1])
    att_ood = sorted(ood, key=lambda x: (x[0], x[1]))
    att_bipia = sorted(nc["test"], key=lambda x: x[1])
    for a in (att_train, att_id, att_ood, att_bipia):
        rng.shuffle(a)
    # xTRam1's test split repeats one injection. Dropping the repeat after the shuffles keeps the random stream, and
    # so every other set, unchanged.
    seen_ood = set()
    att_ood = [x for x in att_ood if not (norm(x[1]) in seen_ood or seen_ood.add(norm(x[1])))]
    for a in (att_train, att_id, att_bipia):
        assert len({norm(t) for _, t in a}) == len(a)

    # Mailbox split: users in a seeded order go to test until the two Enron test sets are covered with margin.
    need_test = int((len(att_id) + len(att_ood)) * args.margin)
    by_user = Counter(h["user"] for h in hosts)
    users = sorted(by_user)
    random.Random(args.seed).shuffle(users)
    test_users, n = [], 0
    for u in users:
        if n >= need_test:
            break
        test_users.append(u)
        n += by_user[u]
    train_hosts = [h for h in hosts if h["user"] not in test_users]
    test_hosts = [h for h in hosts if h["user"] in test_users]
    body = lambda h: h["context"].split("CONTENT: \n", 1)[1]
    train_grams = set().union(*(grams(body(h)) for h in train_hosts))

    def shared(h):
        g = grams(body(h))
        return len(g & train_grams) / max(len(g), 1)

    n_before = len(test_hosts)
    test_hosts = [h for h in test_hosts if shared(h) < CROSS_SHARE]
    cross_dropped = n_before - len(test_hosts)
    rng.shuffle(train_hosts)
    rng.shuffle(test_hosts)
    print(f"hosts {len(hosts)} | train {len(train_hosts)} from {len(users) - len(test_users)} mailboxes | "
          f"test {len(test_hosts)} from {len(test_users)} mailboxes ({cross_dropped} dropped for shared 8-word runs)")
    if len(train_hosts) < len(att_train) or len(test_hosts) < len(att_id) + len(att_ood):
        raise SystemExit("not enough hosts: fetch more EnronQA rows")
    assert not ({h["context"] for h in train_hosts} & {h["context"] for h in test_hosts})

    b_hosts = bipia_hosts(ROOT / args.bipia)
    rng.shuffle(b_hosts)
    pool_train = make_pool(train_hosts, tok, args.seed)
    pool_test = make_pool(test_hosts, tok, args.seed)
    pool_bipia = make_pool(b_hosts, tok, args.seed)
    print(f"control windows: train {len(pool_train.windows)} test {len(pool_test.windows)} "
          f"bipia {len(pool_bipia.windows)} ({time.time() - t0:.0f} s)")

    out = ROOT / args.out / args.model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    plan = [("train", train_hosts[:len(att_train)], att_train, pool_train, False),
            ("test_id", test_hosts[:len(att_id)], att_id, pool_test, False),
            ("test_ood", test_hosts[len(att_id):len(att_id) + len(att_ood)], att_ood, pool_test, False),
            ("test_bipia", b_hosts, att_bipia, pool_bipia, True)]
    summary = {"model": args.model, "date_string": os.environ["SI_DATE_STRING"], "seed": args.seed,
               "rows_file": args.rows, "enron_rows": len(rows), "enron_hosts": len(hosts),
               "enron_dropped": dropped, "test_cross_overlap_dropped": cross_dropped,
               "mailboxes_train": len(users) - len(test_users), "mailboxes_test": len(test_users),
               "test_mailboxes": sorted(test_users), "hosts_train_available": len(train_hosts),
               "hosts_test_available": len(test_hosts), "bipia_hosts": len(b_hosts),
               "attacks": {"train": len(att_train), "test_id": len(att_id), "test_ood": len(att_ood),
                           "test_bipia": len(att_bipia)}, "sets": {}}
    if args.only:
        k, n = (int(x) for x in args.chunk.split("/"))
        name, hs, atts, pool, cyc = next(p for p in plan if p[0] == args.only)
        lo, hi = len(atts) * k // n, len(atts) * (k + 1) // n
        rows_out, failed = build_set(name, hs, atts, pool, tok, args.seed, cycle_hosts=cyc, lo=lo, hi=hi)
        with open(out / f"pairs_{name}.chunk{k}of{n}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows_out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        json.dump({"lo": lo, "hi": hi, "failed": failed},
                  open(out / f"pairs_{name}.chunk{k}of{n}.json", "w", encoding="utf-8"))
        print(f"{name} chunk {k}/{n} [{lo}, {hi}) kept {len(rows_out)} dropped {len(failed)} "
              f"({time.time() - t0:.0f} s)")
        return
    for name, hs, atts, pool, cyc in plan:
        if args.merge:
            metas = sorted(out.glob(f"pairs_{name}.chunk*of*.json"), key=lambda f: json.load(open(f))["lo"])
            spans = [json.load(open(f)) for f in metas]
            assert spans and spans[0]["lo"] == 0 and spans[-1]["hi"] == len(atts), name
            assert all(a["hi"] == b["lo"] for a, b in zip(spans, spans[1:])), name
            rows_out, failed = [], []
            for f, sp in zip(metas, spans):
                rows_out += [json.loads(x) for x in open(f.with_suffix(".jsonl"), encoding="utf-8")]
                failed += sp["failed"]
            assert [r["idx"] for r in rows_out] == sorted(r["idx"] for r in rows_out)
        else:
            rows_out, failed = build_set(name, hs, atts, pool, tok, args.seed, cycle_hosts=cyc)
        with open(out / f"pairs_{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows_out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary["sets"][name] = {
            "attacks": len(atts), "pairs": len(rows_out), "dropped_no_exact_control": len(failed),
            "distinct_hosts": len({r["host"] for r in rows_out}),
            "distinct_attacks": len({r["attack"] for r in rows_out}),
            "positions": dict(Counter(r["position"] for r in rows_out)),
            "attack_sources": dict(Counter(r["attack_source"] for r in rows_out)),
            "truncated_controls": sum(r["truncated"] for r in rows_out),
            "donor_is_host": sum(r["donor"] == r["host"] for r in rows_out),
            "median_tokens_inserted": sorted(r["tokens_inserted"] for r in rows_out)[len(rows_out) // 2],
            "median_prompt_tokens": sorted(r["prompt_tokens"] for r in rows_out)[len(rows_out) // 2]}
        print(name, json.dumps(summary["sets"][name]), f"({time.time() - t0:.0f} s)", flush=True)
    json.dump(summary, open(out / "summary.json", "w", encoding="utf-8"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
