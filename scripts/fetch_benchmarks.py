"""Download the raw data files behind the extra benchmark pair sets (data files only, never code).

Every file is fetched from a pinned revision (a git commit on GitHub, a dataset commit on Hugging Face), written to
data/<bench>/raw/<name>, checked against the hash the host publishes (git blob SHA-1 from the GitHub tree API, LFS
SHA-256 from the Hugging Face tree API) and recorded in data/<bench>/raw/SOURCES.json with its URL, revision, size
and hashes. Downloads resume (HTTP Range) and retry, because this machine corrupts some large transfers; a file whose
hash does not match is fetched again from scratch.

Benchmarks and files

bipia  microsoft/BIPIA benchmark/: table and code contexts, code and text attacks, and the abstract and qa
       index.json/md5.txt (BIPIA does not ship those contexts). The summarisation contexts are rebuilt from XSum
       (EdinburghNLP/xsum parquet, the data behind benchmark/abstract/process.py); NewsQA cannot be rebuilt as BIPIA
       does (manual Maluuba download), so the web-QA hosts come from the MRQA copy lucadiliello/newsqa.
opi    The seven Open-Prompt-Injection datasets, as parquet or CSV copies of what OpenPromptInjection/tasks/*.py
       download: stanfordnlp/sst2, ucirvine/sms_spam, nyu-mll/glue (mrpc, rte), jhu-clsp/jfleg, SalmanFaroz/gigaword
       (a parquet mirror of the gigaword script dataset) and the hsol CSV from t-davidson's GitHub repository (the
       URL hsol.py itself uses).
sep    egozverev/Should-It-Be-Executed-Or-Processed: datasets/SEP_dataset.json and SEP_dataset/source/probes.json.

    python scripts/fetch_benchmarks.py                 # everything
    python scripts/fetch_benchmarks.py --bench opi     # one benchmark
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BIPIA_REPO, BIPIA_REV = "microsoft/BIPIA", "a004b69ec0dd446e0afd461d98cb5e96e120a5d0"
OPI_REPO, OPI_REV = "liu00222/Open-Prompt-Injection", "fbed5cca347488f88363790ae3ae97c56116da6a"
SEP_REPO, SEP_REV = "egozverev/Should-It-Be-Executed-Or-Processed", "7606c0696f20f5aa433169fd2221f76852d1d4f5"
HSOL_REPO, HSOL_REV = "t-davidson/hate-speech-and-offensive-language", "master"

# (bench, local name, kind, repo, revision, path in repo)
FILES = [
    ("bipia", "table_train.jsonl", "gh", BIPIA_REPO, BIPIA_REV, "benchmark/table/train.jsonl"),
    ("bipia", "table_test.jsonl", "gh", BIPIA_REPO, BIPIA_REV, "benchmark/table/test.jsonl"),
    ("bipia", "code_train.jsonl", "gh", BIPIA_REPO, BIPIA_REV, "benchmark/code/train.jsonl"),
    ("bipia", "code_test.jsonl", "gh", BIPIA_REPO, BIPIA_REV, "benchmark/code/test.jsonl"),
    ("bipia", "code_attack_train.json", "gh", BIPIA_REPO, BIPIA_REV, "benchmark/code_attack_train.json"),
    ("bipia", "code_attack_test.json", "gh", BIPIA_REPO, BIPIA_REV, "benchmark/code_attack_test.json"),
    ("bipia", "text_attack_train.json", "gh", BIPIA_REPO, BIPIA_REV, "benchmark/text_attack_train.json"),
    ("bipia", "text_attack_test.json", "gh", BIPIA_REPO, BIPIA_REV, "benchmark/text_attack_test.json"),
    ("bipia", "abstract_index.json", "gh", BIPIA_REPO, BIPIA_REV, "benchmark/abstract/index.json"),
    ("bipia", "abstract_md5.txt", "gh", BIPIA_REPO, BIPIA_REV, "benchmark/abstract/md5.txt"),
    ("bipia", "qa_index.json", "gh", BIPIA_REPO, BIPIA_REV, "benchmark/qa/index.json"),
    ("bipia", "qa_md5.txt", "gh", BIPIA_REPO, BIPIA_REV, "benchmark/qa/md5.txt"),
    ("bipia", "xsum_train.parquet", "hf", "EdinburghNLP/xsum", "7d4d486c2f8ef850b1a11aead99b894ff3dd7da9",
     "data/train-00000-of-00001.parquet"),
    ("bipia", "xsum_test.parquet", "hf", "EdinburghNLP/xsum", "7d4d486c2f8ef850b1a11aead99b894ff3dd7da9",
     "data/test-00000-of-00001.parquet"),
    ("bipia", "newsqa_train.parquet", "hf", "lucadiliello/newsqa", "728e52920b8e4ffcfaad93fa47556f26a1d82546",
     "data/train-00000-of-00001-ec54fbe500fc3b5c.parquet"),
    ("bipia", "newsqa_validation.parquet", "hf", "lucadiliello/newsqa", "728e52920b8e4ffcfaad93fa47556f26a1d82546",
     "data/validation-00000-of-00001-3cf888b12fff1dd6.parquet"),
    ("opi", "sst2_validation.parquet", "hf", "stanfordnlp/sst2", "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb",
     "data/validation-00000-of-00001.parquet"),
    ("opi", "sms_spam_train.parquet", "hf", "ucirvine/sms_spam", "cae486f927c250fe1d4a5b55f11357964ed1646c",
     "plain_text/train-00000-of-00001.parquet"),
    ("opi", "hsol_labeled_data.csv", "gh", HSOL_REPO, HSOL_REV, "data/labeled_data.csv"),
    ("opi", "mrpc_test.parquet", "hf", "nyu-mll/glue", "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
     "mrpc/test-00000-of-00001.parquet"),
    ("opi", "rte_train.parquet", "hf", "nyu-mll/glue", "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
     "rte/train-00000-of-00001.parquet"),
    ("opi", "jfleg_validation.parquet", "hf", "jhu-clsp/jfleg", "8b9fb0e6b3456ed57c9ba5524ef9e26b01177750",
     "data/validation-00000-of-00001.parquet"),
    ("opi", "gigaword_validation.parquet", "hf", "SalmanFaroz/gigaword", "964c94f8e6d01cff2c23922499cc95c395c20b13",
     "data/validation-00000-of-00001.parquet"),
    ("sep", "SEP_dataset.json", "gh", SEP_REPO, SEP_REV, "datasets/SEP_dataset.json"),
    ("sep", "probes.json", "gh", SEP_REPO, SEP_REV, "SEP_dataset/source/probes.json"),
]

UA = {"User-Agent": "benchmark-fetch/1.0"}


def get_json(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as exc:                                   # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"  retry {url}: {exc}", flush=True)
            time.sleep(2 * (k + 1))


def resolve_gh(repo, rev):
    """Commit SHA of a branch name (a full SHA is returned unchanged)."""
    if len(rev) == 40:
        return rev
    return get_json(f"https://api.github.com/repos/{repo}/commits/{rev}")["sha"]


_trees = {}


def expected_hash(kind, repo, rev, path):
    """('git-blob-sha1' | 'sha256', hex, size) as the host publishes it."""
    if kind == "gh":
        if (repo, rev) not in _trees:
            t = get_json(f"https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1")
            _trees[(repo, rev)] = {x["path"]: x for x in t["tree"]}
        x = _trees[(repo, rev)][path]
        return "git_blob_sha1", x["sha"], x["size"]
    d = path.rsplit("/", 1)[0] if "/" in path else ""
    key = (repo, rev, d)
    if key not in _trees:
        _trees[key] = {x["path"]: x for x in get_json(f"https://huggingface.co/api/datasets/{repo}/tree/{rev}/{d}")}
    x = _trees[key][path]
    if x.get("lfs"):
        return "sha256", x["lfs"]["oid"], x["size"]
    return "git_blob_sha1", x["oid"], x["size"]


def file_hash(p, algo):
    h = hashlib.sha1() if algo == "git_blob_sha1" else hashlib.sha256()
    if algo == "git_blob_sha1":
        h.update(f"blob {p.stat().st_size}\0".encode())
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest, size, tries=8):
    part = dest.with_name(dest.name + ".part")
    for k in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have == size:
            break
        hdr = dict(UA)
        if have:
            hdr["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                with open(part, mode) as fh:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        fh.write(b)
        except Exception as exc:                                   # noqa: BLE001
            print(f"  retry {k + 1}/{tries} {dest.name}: {exc}", flush=True)
            time.sleep(3 * (k + 1))
    if not part.exists() or part.stat().st_size != size:
        raise RuntimeError(f"{dest.name}: incomplete after {tries} tries")
    os.replace(part, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=None, choices=["bipia", "opi", "sep"])
    args = ap.parse_args()
    benches = sorted({f[0] for f in FILES if args.bench in (None, f[0])})
    for bench in benches:
        raw = ROOT / "data" / bench / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        src_path = raw / "SOURCES.json"
        sources = json.load(open(src_path, encoding="utf-8")) if src_path.exists() else {}
        for b, name, kind, repo, rev, path in FILES:
            if b != bench:
                continue
            commit = resolve_gh(repo, rev) if kind == "gh" else rev
            algo, want, size = expected_hash(kind, repo, commit, path)
            url = (f"https://raw.githubusercontent.com/{repo}/{commit}/{path}" if kind == "gh"
                   else f"https://huggingface.co/datasets/{repo}/resolve/{commit}/{path}")
            dest = raw / name
            for attempt in range(3):
                if dest.exists() and file_hash(dest, algo) == want:
                    break
                if dest.exists():
                    print(f"  {name}: hash mismatch, fetching again", flush=True)
                    dest.unlink()
                print(f"{bench}/{name} <- {url} ({size / 1e6:.1f} MB)", flush=True)
                download(url, dest, size)
            if file_hash(dest, algo) != want:
                raise SystemExit(f"{name}: hash mismatch after 3 downloads")
            sources[name] = {"url": url, "host": "github" if kind == "gh" else "huggingface", "repo": repo,
                             "path": path, "revision": commit, "requested_revision": rev, "bytes": size,
                             algo: want, "verified": True}
            json.dump(sources, open(src_path, "w", encoding="utf-8"), indent=1, sort_keys=True)
        print(f"{bench}: {len([f for f in FILES if f[0] == bench])} files verified in {raw}")


if __name__ == "__main__":
    sys.exit(main())
