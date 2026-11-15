#!/usr/bin/env python3
"""Backward-compatible shortcut for ``build_indexes.py demo``."""

from __future__ import annotations

from pathlib import Path

from paperlens.data_loader import load_beir_dataset
from paperlens.service import PaperLensService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    dataset = load_beir_dataset(PROJECT_ROOT / "data" / "demo", name="PaperLens demo")
    service = PaperLensService(dataset, cache_dir=PROJECT_ROOT / "data" / "cache")
    cache_path = service.warm_dense_index()
    print(f"Validated {len(dataset.documents)} documents and {len(dataset.queries)} queries")
    print(f"Dense index: {cache_path}")


if __name__ == "__main__":
    main()
