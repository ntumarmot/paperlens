#!/usr/bin/env python3
"""Download the NPL (Vaswani) collection and convert it to BEIR format in data/npl.

NPL holds short physics and electronic-engineering abstracts. The TREC-format
copy distributed with PyTerrier is used, pinned to one commit.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

COMMIT = "bb6ef83a0c4379ff26a93ed92d305b01e68e5bd7"
BASE_URL = (
    "https://raw.githubusercontent.com/terrier-org/pyterrier/"
    f"{COMMIT}/tests/fixtures/vaswani_npl/"
)
SOURCES = {"corpus": "corpus/doc-text.trec", "queries": "query-text.trec", "qrels": "qrels"}
EXPECTED = {"documents": 11_429, "queries": 93, "qrels": 2_083}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def split_title(text: str) -> tuple[str, str]:
    """Split at the first double space, which marks a sentence or title break.

    The raw file has no title field. Title and abstract are indexed together, so
    this only affects display and never adds or removes a searchable word.
    """
    head, _, rest = text.strip().partition("  ")
    return " ".join(head.split()), " ".join(rest.split())


def convert(corpus: str, queries: str, qrels: str) -> tuple[list[dict], list[dict], list[tuple]]:
    documents = []
    pattern = r"<DOCNO>\s*(\S+?)\s*</DOCNO>(.*?)</DOC>"
    for doc_id, text in re.findall(pattern, corpus, re.S):
        title, abstract = split_title(text)
        documents.append({"_id": doc_id, "title": title, "text": abstract})
    topics = [
        {"_id": query_id.strip(), "text": " ".join(text.split()).lower()}
        for query_id, text in re.findall(
            r"<num>(.*?)</num>\s*<title>(.*?)</title>", queries, re.S
        )
    ]
    judgments = []
    for line in qrels.splitlines():
        if line.strip():
            query_id, _, doc_id, score = line.split()
            judgments.append((query_id, doc_id, int(score)))
    return documents, topics, judgments


def write(target: Path, documents: list[dict], topics: list[dict], judgments: list[tuple]) -> None:
    (target / "qrels").mkdir(parents=True, exist_ok=True)
    for name, rows in (("corpus", documents), ("queries", topics)):
        lines = "".join(json.dumps(row) + "\n" for row in rows)
        (target / f"{name}.jsonl").write_text(lines, encoding="utf-8")
    lines = "".join(f"{q}\t{d}\t{s}\n" for q, d, s in judgments)
    (target / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n" + lines, encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=PROJECT_ROOT / "data" / "npl")
    args = parser.parse_args()
    raw = {}
    for name, path in SOURCES.items():
        print(f"Downloading {path}")
        with urllib.request.urlopen(BASE_URL + path, timeout=60) as response:
            raw[name] = response.read().decode("utf-8")
    documents, topics, judgments = convert(raw["corpus"], raw["queries"], raw["qrels"])
    counts = {"documents": len(documents), "queries": len(topics), "qrels": len(judgments)}
    if counts != EXPECTED:
        raise SystemExit(f"Unexpected collection size: {counts}, expected {EXPECTED}")
    write(args.target, documents, topics, judgments)
    print(f"NPL is ready: {args.target} {counts}")


if __name__ == "__main__":
    main()
