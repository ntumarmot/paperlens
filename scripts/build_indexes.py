#!/usr/bin/env python3
"""Validate a local dataset and precompute its dense embedding index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paperlens.data_loader import load_beir_dataset
from paperlens.service import PaperLensService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def reuse_benchmark_embeddings(dense, dataset: str) -> None:
    """Copy embeddings computed by scripts/run_benchmark.py into the app's cache.

    Both caches key on the same document fingerprint, so a match means the
    same model encoded exactly the same texts.
    """

    slug = dense.model_name.replace("/", "--")
    root = PROJECT_ROOT / "data" / "cache" / "benchmarks" / dataset
    for candidate in sorted(root.glob(f"{slug}--*--{dense.fingerprint}/embeddings.npy")):
        embeddings = np.load(candidate).astype(np.float32, copy=False)
        if len(embeddings) != len(dense.documents):
            continue
        metadata = json.dumps(
            {"fingerprint": dense.fingerprint, "model": dense.model_name, "count": len(embeddings)}
        )
        dense.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dense.cache_path, embeddings=embeddings, metadata=metadata)
        print(f"Reused benchmark embeddings: {candidate.parent.name}")
        return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", choices=["demo", "scifact", "scidocs", "litsearch"], nargs="?", default="demo"
    )
    parser.add_argument("--force", action="store_true", help="Recompute an existing embedding file")
    args = parser.parse_args()

    dataset = load_beir_dataset(PROJECT_ROOT / "data" / args.dataset, name=args.dataset)
    service = PaperLensService(dataset, cache_dir=PROJECT_ROOT / "data" / "cache")
    dense = service.dense
    if not args.force and not dense.cache_path.exists():
        reuse_benchmark_embeddings(dense, args.dataset)
    dense.build_index(force=args.force)
    print(f"Validated {len(dataset.documents)} documents and {len(dataset.queries)} queries")
    print(f"Dense index: {service.dense.cache_path}")


if __name__ == "__main__":
    main()
