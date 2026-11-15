"""Command-line entry points used for repeatable experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paperlens.data_loader import load_beir_dataset
from paperlens.evaluation import evaluate_method
from paperlens.service import PaperLensService


def evaluate_main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PaperLens on a BEIR-style dataset")
    parser.add_argument("--dataset", type=Path, default=Path("data/demo"))
    parser.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--expand", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    dataset = load_beir_dataset(args.dataset)
    service = PaperLensService(dataset, cache_dir=Path("data/cache"))
    result = evaluate_method(
        service,
        args.method,
        top_k=args.top_k,
        use_expansion=args.expand,
    )
    payload = {"method": result.method, "metrics": result.metrics}
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    evaluate_main()
