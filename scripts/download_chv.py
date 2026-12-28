#!/usr/bin/env python3
"""Download the open-access Consumer Health Vocabulary (CHV) into data/chv.

Source: https://biomedinfo.smhs.gwu.edu/chv-files (CHV_Flatfiles_All_2022.zip,
whose concept-term file dates from 2011-02-04).
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from download_scifact import safe_extract

CHV_URL = (
    "https://biomedinfo.smhs.gwu.edu/sites/g/files/zaskib881/files/2022-02/"
    "CHV_Flatfiles_All_2022.zip"
)
CHV_FILE = "CHV_concepts_terms_flatfile_20110204.tsv"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = PROJECT_ROOT / "data" / "chv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args()
    target = args.target.resolve()
    if (target / CHV_FILE).exists():
        print(f"CHV already exists: {target / CHV_FILE}")
        return

    with tempfile.TemporaryDirectory(prefix="paperlens-chv-") as temporary_dir:
        temporary = Path(temporary_dir)
        archive_path = temporary / "chv.zip"
        print(f"Downloading {CHV_URL}")
        request = urllib.request.Request(CHV_URL, headers={"User-Agent": "PaperLens/0.1"})
        with (
            urllib.request.urlopen(request, timeout=120) as response,
            archive_path.open("wb") as output,
        ):
            shutil.copyfileobj(response, output)
        with zipfile.ZipFile(archive_path) as archive:
            safe_extract(archive, temporary / "unzipped")
        found = list((temporary / "unzipped").rglob(CHV_FILE))
        if not found:
            raise SystemExit(f"Download finished, but {CHV_FILE} was not in the archive")
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(found[0], target / CHV_FILE)
    print(f"CHV is ready: {target / CHV_FILE}")


if __name__ == "__main__":
    main()
