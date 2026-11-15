#!/usr/bin/env python3
"""Validate a local dataset and precompute its dense embedding index."""

from __future__ import annotations

import argparse
from pathlib import Path

from paperlens.data_loader import load_beir_dataset
from paperlens.service import PaperLensService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["demo", "scifact"], nargs="?", default="demo")
    parser.add_argument("--force", action="store_true", help="Recompute an existing embedding file")
    args = parser.parse_args()

    dataset = load_beir_dataset(PROJECT_ROOT / "data" / args.dataset, name=args.dataset)
    service = PaperLensService(dataset, cache_dir=PROJECT_ROOT / "data" / "cache")
    service.dense.build_index(force=args.force)
    print(f"Validated {len(dataset.documents)} documents and {len(dataset.queries)} queries")
    print(f"Dense index: {service.dense.cache_path}")


if __name__ == "__main__":
    main()
