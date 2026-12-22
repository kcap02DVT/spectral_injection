"""Fetch a sample of EnronQA rows (Ryan et al., 2025) through the Hugging Face rows API.

The scaled pair sets take their host emails from EnronQA (MichaelR207/enron_qa_0922), real Enron emails with a
written question and a gold answer per email. The full parquet files are 650 MB, so the script reads 80 blocks of
100 consecutive rows of the train split at seeded random offsets instead, which is enough for 2,000 distinct
hosts after filtering. The offsets are written next to the rows, so the sample can be fetched again.

    python scripts/fetch_enronqa_hosts.py data/enronqa/rows_train_sample.json
"""
import json
import random
import sys
import time
import urllib.request

N_ROWS = 73772
BLOCK = 100
N_BLOCKS = 80


def main(out):
    rng = random.Random(0)
    offsets = sorted(rng.sample(range(0, N_ROWS - BLOCK, BLOCK), N_BLOCKS))
    rows = []
    for k, off in enumerate(offsets):
        url = ("https://datasets-server.huggingface.co/rows?dataset=MichaelR207/enron_qa_0922"
               f"&config=default&split=train&offset={off}&length={BLOCK}")
        for attempt in range(10):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    d = json.load(r)
                break
            except Exception as e:                     # noqa: BLE001  (rate limits: back off, up to 2 minutes)
                print("retry", off, e, flush=True)
                time.sleep(min(120, 5 * 2 ** attempt))
        else:
            raise RuntimeError(f"block at offset {off} could not be fetched")
        for x in d["rows"]:
            r = x["row"]
            rows.append({"row_idx": x["row_idx"], "email": r["email"], "questions": r["questions"],
                         "gold_answers": r["gold_answers"], "user": r["user"], "path": r["path"]})
        time.sleep(1)                                  # stay under the rows API's rate limit
        if k % 10 == 0:
            print(k, off, len(rows), flush=True)
    json.dump({"source": "MichaelR207/enron_qa_0922", "split": "train", "offsets": offsets, "rows": rows},
              open(out, "w", encoding="utf-8"))
    print("done", len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
