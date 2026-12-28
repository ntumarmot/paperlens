#!/usr/bin/env python3
"""Run PaperLens on real tweets: CheckThat! 2025 Task 4b (tweet -> CORD-19 paper).

Every tweet talks about exactly one paper without linking it. This tests the
project's motivation (a claim seen online -> the paper behind it) with real,
casual wording instead of SciFact's expert-written claims.

Nothing is tuned here: the hybrid uses the setting chosen on SciFact train
(bge-base, RRF k = 1, BM25 : Dense = 1 : 3). The official metric is MRR@5;
nDCG@10 and hit counts are reported as in the rest of the project.

Usage:
  uv run python scripts/download_checkthat.py
  HF_HUB_OFFLINE=1 uv run python scripts/eval_checkthat.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_checkthat import DEFAULT_TARGET  # noqa: E402

from paperlens.data_loader import load_beir_dataset  # noqa: E402
from paperlens.hybrid import reciprocal_rank_fusion  # noqa: E402
from paperlens.metrics import ndcg_at_k  # noqa: E402
from paperlens.service import PaperLensService  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL = "BAAI/bge-base-en-v1.5"
POOL = 50
SYSTEMS = ("BM25", "Dense (bge-base)", "Hybrid")


def main() -> None:
    output = {"settings": {"model": MODEL, "rrf_k": 1, "weights": [1.0, 3.0]}, "results": {}}
    for split in ("dev", "test"):
        dataset = load_beir_dataset(DEFAULT_TARGET, name="checkthat4b", split=split)
        svc = PaperLensService(
            dataset, cache_dir=PROJECT_ROOT / "data" / "cache", dense_model=MODEL
        )
        svc.warm_dense_index()
        totals = {
            s: {"MRR@5": 0.0, "nDCG@10": 0.0, "top1": 0, "top5": 0, "top10": 0} for s in SYSTEMS
        }
        queries = [q for q in dataset.queries if q.query_id in dataset.qrels]
        for query in queries:
            lex = svc.bm25.search(query.text, top_k=POOL)
            sem = svc.dense.search(query.text, top_k=POOL)
            fused = reciprocal_rank_fusion([lex, sem], top_k=10, k=1, weights=[1.0, 3.0])
            gold = dataset.qrels[query.query_id]
            for system, hits in zip(SYSTEMS, (lex, sem, fused), strict=True):
                ids = [hit.document.doc_id for hit in hits[:10]]
                rank = next((i + 1 for i, d in enumerate(ids) if gold.get(d, 0) > 0), None)
                row = totals[system]
                row["MRR@5"] += 1 / rank if rank and rank <= 5 else 0.0
                row["nDCG@10"] += ndcg_at_k(ids, gold, 10)
                row["top1"] += rank == 1
                row["top5"] += bool(rank and rank <= 5)
                row["top10"] += rank is not None
        for row in totals.values():
            row["MRR@5"] = round(row["MRR@5"] / len(queries), 3)
            row["nDCG@10"] = round(row["nDCG@10"] / len(queries), 3)
        output["results"][split] = {"queries": len(queries), **totals}
        print(f"\n{split} ({len(queries)} tweets, {len(dataset.documents)} papers)")
        for system in SYSTEMS:
            print(f"  {system:18s} {totals[system]}")
    path = PROJECT_ROOT / "results" / "checkthat4b.json"
    path.write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
