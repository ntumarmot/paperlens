#!/usr/bin/env python3
"""Compare dense models on SciFact with the same train-only protocol.

For every model: build its embedding index, tune RRF on the train qrels,
and record train scores. The model is chosen by tuned-hybrid train score.
Test numbers are computed for every model for the report, but they are
never used to choose a model or an RRF setting.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

from tune_rrf import (
    PROJECT_ROOT,
    RRF_KS,
    TOP_K,
    _evaluate,
    _pools,
    _service,
    _single,
)

# Wider than the report's grid: once the dense model beats BM25, the dense
# ranker may deserve more weight than BM25, or even to be used alone.
DENSE_WEIGHTS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)

CANDIDATES = (
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    "BAAI/bge-small-en-v1.5",
    "intfloat/e5-small-v2",
    "BAAI/bge-base-en-v1.5",
)


def _run(model: str, metric: str, pool_size: int) -> dict:
    started = time.perf_counter()
    train = _service("train", model)
    train.warm_dense_index()
    index_seconds = time.perf_counter() - started

    train_pools = _pools(train, pool_size)
    qrels = train.dataset.qrels
    grid = [
        {
            "k": k,
            "weights": [1.0, w],
            "metrics": _evaluate(train_pools, qrels, k=k, weights=(1.0, w)),
        }
        for k, w in itertools.product(RRF_KS, DENSE_WEIGHTS)
    ]
    best = max(grid, key=lambda row: row["metrics"][metric])
    train_dense = _single(train_pools, qrels, 1)
    # Pure dense is a legitimate configuration too; choose it on train if it wins.
    use_dense_only = train_dense[metric] > best["metrics"][metric]

    test = _service("test", model)
    test_pools = _pools(test, pool_size)
    test_qrels = test.dataset.qrels
    return {
        "model": model,
        "index_seconds": round(index_seconds, 1),
        "best_rrf": {"k": best["k"], "weights": best["weights"]},
        "selected_config": "dense_only" if use_dense_only else "hybrid_tuned",
        "train": {
            "dense": train_dense,
            "hybrid_tuned": best["metrics"],
        },
        "test": {
            "dense": _single(test_pools, test_qrels, 1),
            "hybrid_tuned": _evaluate(
                test_pools, test_qrels, k=best["k"], weights=tuple(best["weights"])
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", default=f"nDCG@{TOP_K}")
    parser.add_argument("--models", nargs="+", default=list(CANDIDATES))
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "results" / "dense_model_comparison.json"
    )
    args = parser.parse_args()
    pool_size = max(TOP_K * 4, 50)

    rows = []
    for model in args.models:
        row = _run(model, args.metric, pool_size)
        rows.append(row)
        print(
            f"{model:<50} train dense={row['train']['dense'][args.metric]:.4f} "
            f"hybrid={row['train']['hybrid_tuned'][args.metric]:.4f} "
            f"(k={row['best_rrf']['k']}, w={row['best_rrf']['weights'][1]}) "
            f"pick={row['selected_config']} "
            f"| test dense={row['test']['dense'][args.metric]:.4f} "
            f"hybrid={row['test']['hybrid_tuned'][args.metric]:.4f}",
            flush=True,
        )

    def train_score(row: dict) -> float:
        return row["train"][
            "dense" if row["selected_config"] == "dense_only" else "hybrid_tuned"
        ][args.metric]

    selected = max(rows, key=train_score)
    print(
        f"Selected on train: {selected['model']} ({selected['selected_config']}) "
        f"RRF {selected['best_rrf']}"
    )

    test_service = _service("test")
    bm25_test = _single(_pools(test_service, pool_size), test_service.dataset.qrels, 0)
    payload = {
        "selection_metric": args.metric,
        "selection_split": "train",
        "selected": {
            "model": selected["model"],
            "config": selected["selected_config"],
            **selected["best_rrf"],
        },
        "bm25_test": bm25_test,
        "models": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
