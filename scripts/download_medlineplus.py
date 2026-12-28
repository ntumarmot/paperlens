#!/usr/bin/env python3
"""Download the latest MedlinePlus health-topics XML into data/medlineplus.

MedlinePlus publishes a new file most days at https://medlineplus.gov/xml.html.
The file is saved as mplus_topics.xml; the original file name (with its date)
is written next to it in SOURCE.txt.
"""

from __future__ import annotations

import argparse
import re
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from download_scifact import safe_extract

INDEX_URL = "https://medlineplus.gov/xml.html"
ZIP_LINK = re.compile(r'href="(https://medlineplus\.gov/xml/mplus_topics_compressed_[\d-]+\.zip)"')
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = PROJECT_ROOT / "data" / "medlineplus"
TOPICS_FILE = "mplus_topics.xml"


def _get(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": "PaperLens/0.1"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args()
    target = args.target.resolve()
    if (target / TOPICS_FILE).exists():
        print(f"MedlinePlus already exists: {target / TOPICS_FILE}")
        return

    with urllib.request.urlopen(_get(INDEX_URL), timeout=60) as response:
        links = ZIP_LINK.findall(response.read().decode("utf-8", errors="replace"))
    if not links:
        raise SystemExit(f"No health-topics zip found on {INDEX_URL}")
    url = sorted(links)[-1]

    with tempfile.TemporaryDirectory(prefix="paperlens-medlineplus-") as temporary_dir:
        temporary = Path(temporary_dir)
        archive_path = temporary / "topics.zip"
        print(f"Downloading {url}")
        with urllib.request.urlopen(_get(url), timeout=180) as response:
            with archive_path.open("wb") as output:
                shutil.copyfileobj(response, output)
        with zipfile.ZipFile(archive_path) as archive:
            safe_extract(archive, temporary / "unzipped")
        found = sorted((temporary / "unzipped").rglob("mplus_topics_*.xml"))
        if not found:
            raise SystemExit("Download finished, but no mplus_topics_*.xml was in the archive")
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(found[0], target / TOPICS_FILE)
        (target / "SOURCE.txt").write_text(f"{url}\n{found[0].name}\n", encoding="utf-8")
    print(f"MedlinePlus is ready: {target / TOPICS_FILE} ({found[0].name})")


if __name__ == "__main__":
    main()
