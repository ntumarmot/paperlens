#!/usr/bin/env python3
"""Download the BEIR SciFact archive into data/scifact."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DATASET_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = PROJECT_ROOT / "data" / "scifact"


def safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    resolved_destination = destination.resolve()
    for member in archive.infolist():
        output_path = (destination / member.filename).resolve()
        if not output_path.is_relative_to(resolved_destination):
            raise RuntimeError(f"Archive contains an unsafe path: {member.filename}")
    archive.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args()
    target = args.target.resolve()

    if (target / "corpus.jsonl").exists():
        print(f"SciFact already exists: {target}")
        return
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"Target exists and is not empty; refusing to overwrite: {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="paperlens-scifact-") as temporary_dir:
        archive_path = Path(temporary_dir) / "scifact.zip"
        print(f"Downloading {DATASET_URL}")
        request = urllib.request.Request(DATASET_URL, headers={"User-Agent": "PaperLens/0.1"})
        with (
            urllib.request.urlopen(request, timeout=60) as response,
            archive_path.open("wb") as output,
        ):
            shutil.copyfileobj(response, output)
        print(f"Downloaded {archive_path.stat().st_size / 1024 / 1024:.1f} MiB")
        with zipfile.ZipFile(archive_path) as archive:
            safe_extract(archive, target.parent)

    if not (target / "corpus.jsonl").exists():
        raise SystemExit("Download finished, but data/scifact/corpus.jsonl was not found")
    print(f"SciFact is ready: {target}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Download cancelled")
