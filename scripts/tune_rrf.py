#!/usr/bin/env python3
"""Tune RRF (k, BM25/Dense weights) on SciFact train qrels, then test once.

BEIR SciFact has no validation split, so the train qrels act as the tuning
set. The test split is only touched after the best setting is frozen.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from paperlens.data_loader import load_beir_dataset
from paperlens.hybrid import reciprocal_rank_fusion
from paperlens.metrics import evaluate_rankings
from paperlens.service import PaperLensService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Same grid as the report (Section "Tuning the Fusion"); BM25 weight is fixed at 1.
DENSE_WEIGHTS = (0.25, 0.5, 0.75, 1.0)
RRF_KS = (1, 5, 10, 30, 60)
TOP_K = 10
# The report's tuning section used this model; keep it as the default so the
# script reproduces results/rrf_tuning.json. Pass --dense-model for others.
REPORT_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"


def _pools(service: PaperLensService, pool_size: int):
    pools = {}
    for query in service.dataset.queries:
        if query.query_id not in service.dataset.qrels:
            continue
        pools[query.query_id] = (
            service.bm25.search(query.text, top_k=pool_size),
            service.dense.search(query.text, top_k=pool_size),
        )
    return pools


def _evaluate(pools, qrels, *, k: int, weights: tuple[float, float]) -> dict[str, float]:
    rankings = {
        qid: [
            hit.document.doc_id
            for hit in reciprocal_rank_fusion(
                [lexical, semantic], top_k=TOP_K, k=k, weights=list(weights)
            )
        ]
        for qid, (lexical, semantic) in pools.items()
    }
    metrics = evaluate_rankings(rankings, qrels, k_values=(5, TOP_K))
    metrics[f"MAP@{TOP_K}"] = metrics.pop("MAP")
    metrics[f"MRR@{TOP_K}"] = metrics.pop("MRR")
    return metrics


def _single(pools, qrels, index: int) -> dict[str, float]:
    rankings = {
        qid: [hit.document.doc_id for hit in pair[index][:TOP_K]] for qid, pair in pools.items()
    }
    metrics = evaluate_rankings(rankings, qrels, k_values=(5, TOP_K))
    metrics[f"MAP@{TOP_K}"] = metrics.pop("MAP")
    metrics[f"MRR@{TOP_K}"] = metrics.pop("MRR")
    return metrics


def _service(split: str, dense_model: str = REPORT_MODEL) -> PaperLensService:
    dataset = load_beir_dataset(PROJECT_ROOT / "data" / "scifact", name="scifact", split=split)
    return PaperLensService(
        dataset, cache_dir=PROJECT_ROOT / "data" / "cache", dense_model=dense_model
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", default=f"nDCG@{TOP_K}")
    parser.add_argument("--dense-model", default=REPORT_MODEL)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "rrf_tuning.json")
    args = parser.parse_args()
    pool_size = max(TOP_K * 4, 50)

    train = _service("train", args.dense_model)
    train_pools = _pools(train, pool_size)
    grid = []
    for k, dense_weight in itertools.product(RRF_KS, DENSE_WEIGHTS):
        weights = (1.0, dense_weight)
        metrics = _evaluate(train_pools, train.dataset.qrels, k=k, weights=weights)
        grid.append({"k": k, "weights": list(weights), "metrics": metrics})
        print(f"k={k:>3} w_dense={dense_weight:<4} {args.metric}={metrics[args.metric]:.4f}")

    train_baselines = {
        "bm25": _single(train_pools, train.dataset.qrels, 0),
        "dense": _single(train_pools, train.dataset.qrels, 1),
    }
    for name, metrics in train_baselines.items():
        print(f"train {name:<5} {args.metric}={metrics[args.metric]:.4f}")

    best = max(grid, key=lambda row: row["metrics"][args.metric])
    print(f"Best on train: k={best['k']} weights={best['weights']}")

    test = _service("test", args.dense_model)
    test_pools = _pools(test, pool_size)
    test_results = {
        "bm25": _single(test_pools, test.dataset.qrels, 0),
        "dense": _single(test_pools, test.dataset.qrels, 1),
        "hybrid_default": _evaluate(test_pools, test.dataset.qrels, k=60, weights=(1.0, 1.0)),
        "hybrid_tuned": _evaluate(
            test_pools, test.dataset.qrels, k=best["k"], weights=tuple(best["weights"])
        ),
    }
    payload = {
        "dense_model": args.dense_model,
        "selection_metric": args.metric,
        "tuning_split": "train",
        "train_queries": len(train_pools),
        "test_queries": len(test_pools),
        "best": {"k": best["k"], "weights": best["weights"]},
        "train_baselines": train_baselines,
        "train_grid": grid,
        "test": test_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, metrics in test_results.items():
        summary = "  ".join(
            f"{key}={metrics[key]:.4f}"
            for key in (
                f"MAP@{TOP_K}", f"MRR@{TOP_K}", f"Recall@{TOP_K}", f"P@{TOP_K}", f"nDCG@{TOP_K}"
            )
        )
        print(f"test {name:<15} {summary}")


if __name__ == "__main__":
    main()
