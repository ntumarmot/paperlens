#!/usr/bin/env python3
"""Download CheckThat! 2025 Task 4b and convert it to BEIR format in data/checkthat4b.

Task 4b (scientific claim source retrieval): each query is a tweet that talks
about a COVID-19 paper without linking it; the answer is that paper's cord_uid
in a collection of 7,718 CORD-19 papers. Source:
https://gitlab.com/checkthat_lab/clef2025-checkthat-lab/-/tree/main/task4/subtask_4b

The paper collection is distributed as a pandas pickle. Unpickling can run
arbitrary code, so it is read with an unpickler that only accepts the pandas,
numpy and builtins classes a DataFrame needs, and is then rewritten as JSONL.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import pickle
import urllib.parse
import urllib.request
from pathlib import Path

BASE = (
    "https://gitlab.com/api/v4/projects/checkthat_lab%2Fclef2025-checkthat-lab/"
    "repository/files/{path}/raw?ref=main"
)
FOLDER = "task4/subtask_4b/"
COLLECTION = "subtask4b_collection_data.pkl"
# BEIR split name -> tweet file. The released test file has no labels; the gold file has.
SPLITS = {
    "train": "subtask4b_query_tweets_train.tsv",
    "dev": "subtask4b_query_tweets_dev.tsv",
    "test": "subtask4b_query_tweets_test_gold.tsv",
}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = PROJECT_ROOT / "data" / "checkthat4b"
ALLOWED_MODULES = ("numpy", "pandas")
ALLOWED_BUILTINS = {"slice"}


class _DataFrameUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        top = module.split(".")[0]
        if top in ALLOWED_MODULES or (module == "builtins" and name in ALLOWED_BUILTINS):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def _fetch(name: str) -> bytes:
    url = BASE.format(path=urllib.parse.quote(FOLDER + name, safe=""))
    request = urllib.request.Request(url, headers={"User-Agent": "PaperLens/0.1"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args()
    target = args.target.resolve()
    if (target / "corpus.jsonl").exists():
        print(f"CheckThat! 4b already exists: {target}")
        return
    (target / "qrels").mkdir(parents=True, exist_ok=True)

    print(f"Downloading {COLLECTION}")
    frame = _DataFrameUnpickler(io.BytesIO(_fetch(COLLECTION))).load()
    with (target / "corpus.jsonl").open("w", encoding="utf-8") as corpus:
        for row in frame.itertuples(index=False):
            record = {
                "_id": str(row.cord_uid),
                "title": str(row.title or ""),
                "text": str(row.abstract or "") if row.abstract == row.abstract else "",
            }
            corpus.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  {len(frame)} papers")

    with (target / "queries.jsonl").open("w", encoding="utf-8") as queries:
        for split, name in SPLITS.items():
            print(f"Downloading {name}")
            text = _fetch(name).decode("utf-8")
            rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
            with (target / "qrels" / f"{split}.tsv").open("w", encoding="utf-8") as qrels:
                qrels.write("query-id\tcorpus-id\tscore\n")
                for row in rows:
                    query_id = f"{split}-{row['post_id'].strip()}"
                    record = {"_id": query_id, "text": row["tweet_text"].strip()}
                    queries.write(json.dumps(record, ensure_ascii=False) + "\n")
                    qrels.write(f"{query_id}\t{row['cord_uid'].strip()}\t1\n")
            print(f"  {split}: {len(rows)} tweets")
    print(f"CheckThat! 4b is ready: {target}")


if __name__ == "__main__":
    main()
