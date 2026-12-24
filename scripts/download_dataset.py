#!/usr/bin/env python3
"""Download a benchmark and convert it to BEIR layout under data/<name>.

BEIR layout: corpus.jsonl (_id, title, text), queries.jsonl (_id, text) and
qrels/<split>.tsv (query-id, corpus-id, score). Sources are pinned so that a
rerun produces the same files; data/<name>/manifest.json records the source,
revision, checksums and counts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"

LITSEARCH_REPO = "princeton-nlp/LitSearch"
# Pinned commit of the Hugging Face dataset repository.
LITSEARCH_REVISION = "9573fb284a1026c998df47024b888a163f0f0e25"
# BEIR's Hugging Face mirror (same files as the UKP zip, parquet, much smaller).
BEIR_HF_REVISIONS = {
    "BeIR/scidocs": "acebceec772628c6679d76d6cff30ad517d17f4e",
    "BeIR/scidocs-qrels": "735ea1048e37b1ebce14c6dc3d33a5edaf66d3dc",
}

DATASETS = {
    "scifact": {"kind": "beir", "license": "CC BY-NC 2.0 (SciFact)", "task": "claim → paper"},
    "scidocs": {
        "kind": "beir-hf",
        "license": "CC BY-SA 4.0 (BEIR/scidocs card)",
        "task": "citation prediction: paper title → cited/co-cited papers",
    },
    "litsearch": {
        "kind": "litsearch",
        "license": "see https://github.com/princeton-nlp/LitSearch (HF card states none)",
        "task": "literature-search question → ML/NLP paper (title + abstract)",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    resolved_destination = destination.resolve()
    for member in archive.infolist():
        output_path = (destination / member.filename).resolve()
        if not output_path.is_relative_to(resolved_destination):
            raise RuntimeError(f"Archive contains an unsafe path: {member.filename}")
    archive.extractall(destination)


def download_beir(name: str, target: Path) -> dict:
    url = BEIR_URL.format(name=name)
    with tempfile.TemporaryDirectory(prefix=f"paperlens-{name}-") as temporary_dir:
        temporary = Path(temporary_dir)
        archive_path = temporary / f"{name}.zip"
        print(f"Downloading {url}")
        request = urllib.request.Request(url, headers={"User-Agent": "PaperLens/0.1"})
        with (
            urllib.request.urlopen(request, timeout=120) as response,
            archive_path.open("wb") as output,
        ):
            shutil.copyfileobj(response, output)
        checksum = sha256(archive_path)
        print(f"Downloaded {archive_path.stat().st_size / 1024 / 1024:.1f} MiB sha256={checksum}")
        extracted = temporary / "extracted"
        with zipfile.ZipFile(archive_path) as archive:
            safe_extract(archive, extracted)
        source = extracted / name
        if not (source / "corpus.jsonl").exists():
            raise SystemExit(f"{name}.zip does not contain {name}/corpus.jsonl")
        shutil.move(str(source), str(target))
    return {"source": url, "archive_sha256": checksum}


def download_beir_hf(name: str, target: Path) -> dict:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    repo, qrels_repo = f"BeIR/{name}", f"BeIR/{name}-qrels"

    def fetch(repository: str, filename: str) -> Path:
        revision = BEIR_HF_REVISIONS[repository]
        print(f"Fetching {repository}@{revision[:8]}/{filename}", flush=True)
        return Path(hf_hub_download(repository, filename, repo_type="dataset", revision=revision))

    staging = target.with_name(target.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "qrels").mkdir(parents=True)
    for config, columns in (("corpus", ["_id", "title", "text"]), ("queries", ["_id", "text"])):
        frame = pd.read_parquet(fetch(repo, f"{config}/{config}-00000-of-00001.parquet"))
        with (staging / f"{config}.jsonl").open("w", encoding="utf-8") as handle:
            for row in frame[columns].itertuples(index=False):
                values = zip(columns, row, strict=True)
                record = {column: str(value or "") for column, value in values}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    shutil.copyfile(fetch(qrels_repo, "test.tsv"), staging / "qrels" / "test.tsv")
    staging.rename(target)
    return {
        "source": [f"https://huggingface.co/datasets/{r}" for r in (repo, qrels_repo)],
        "revision": {r: BEIR_HF_REVISIONS[r] for r in (repo, qrels_repo)},
    }


def download_litsearch(target: Path) -> dict:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    info = HfApi().dataset_info(LITSEARCH_REPO, revision=LITSEARCH_REVISION, files_metadata=True)
    files = {
        sibling.rfilename: sibling.lfs.sha256 if sibling.lfs else sibling.blob_id
        for sibling in info.siblings
        if sibling.rfilename.endswith(".parquet")
        and sibling.rfilename.startswith(("query/", "corpus_clean/"))
    }
    filesystem = HfFileSystem()

    def fetch(prefix: str, columns: list[str]):
        # Range requests fetch only the needed columns: corpus_clean also holds
        # full paper text (~1.2 GB) that title + abstract retrieval never reads.
        frames = []
        for filename in sorted(f for f in files if f.startswith(prefix)):
            print(f"Reading {columns} from {LITSEARCH_REPO}@{LITSEARCH_REVISION[:8]}/{filename}")
            path = f"datasets/{LITSEARCH_REPO}@{LITSEARCH_REVISION}/{filename}"
            frames.append(pq.read_table(path, columns=columns, filesystem=filesystem).to_pandas())
        import pandas as pd

        return pd.concat(frames, ignore_index=True)

    queries = fetch("query/", ["query", "corpusids", "specificity", "quality", "query_set"])
    corpus = fetch("corpus_clean/", ["corpusid", "title", "abstract"])

    staging = target.with_name(target.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "qrels").mkdir(parents=True)
    doc_ids = set()
    with (staging / "corpus.jsonl").open("w", encoding="utf-8") as handle:
        for row in corpus.itertuples(index=False):
            doc_id = str(int(row.corpusid))
            if doc_id in doc_ids:
                raise SystemExit(f"LitSearch corpus has a duplicate corpusid: {doc_id}")
            doc_ids.add(doc_id)
            record = {"_id": doc_id, "title": row.title or "", "text": row.abstract or ""}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    missing_gold = 0
    with (
        (staging / "queries.jsonl").open("w", encoding="utf-8") as query_handle,
        (staging / "qrels" / "test.tsv").open("w", encoding="utf-8", newline="") as qrels_handle,
    ):
        writer = csv.writer(qrels_handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["query-id", "corpus-id", "score"])
        # LitSearch has no query ids; the row position in the pinned release is the id.
        for index, row in enumerate(queries.itertuples(index=False)):
            query_id = f"q{index}"
            metadata = {
                "specificity": int(row.specificity),
                "quality": int(row.quality),
                "query_set": str(row.query_set),
            }
            query_handle.write(
                json.dumps({"_id": query_id, "text": row.query, "metadata": metadata}) + "\n"
            )
            for gold in dict.fromkeys(str(int(value)) for value in row.corpusids):
                if gold not in doc_ids:
                    missing_gold += 1
                    continue
                writer.writerow([query_id, gold, 1])
    if missing_gold:
        raise SystemExit(f"{missing_gold} LitSearch gold ids are not in corpus_clean")
    staging.rename(target)
    return {
        "source": f"https://huggingface.co/datasets/{LITSEARCH_REPO}",
        "revision": LITSEARCH_REVISION,
        "configs": {"query": "full", "corpus": "corpus_clean/full (title + abstract only)"},
        "parquet_sha256": files,
        "query_id_scheme": "q<row index in query/full>",
    }


def summarize(target: Path) -> dict:
    def count_lines(path: Path) -> int:
        with path.open(encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())

    summary = {
        "documents": count_lines(target / "corpus.jsonl"),
        "queries": count_lines(target / "queries.jsonl"),
        "qrels": {},
        "files_sha256": {},
    }
    for path in sorted(target.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            summary["files_sha256"][str(path.relative_to(target))] = sha256(path)
    for qrels_path in sorted((target / "qrels").glob("*.tsv")):
        with qrels_path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        scores: dict[str, int] = {}
        for row in rows:
            scores[row["score"]] = scores.get(row["score"], 0) + 1
        summary["qrels"][qrels_path.stem] = {
            "pairs": len(rows),
            "queries": len({row["query-id"] for row in rows}),
            "score_distribution": scores,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(DATASETS))
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    spec = DATASETS[args.dataset]
    target = (args.target or PROJECT_ROOT / "data" / args.dataset).resolve()

    if (target / "corpus.jsonl").exists():
        print(f"{args.dataset} already exists: {target}")
        if not (target / "manifest.json").exists():
            manifest = {"dataset": args.dataset, **spec, **summarize(target)}
            (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"Target exists and is not empty; refusing to overwrite: {target}")
    if target.exists():
        target.rmdir()
    target.parent.mkdir(parents=True, exist_ok=True)

    if spec["kind"] == "beir":
        provenance = download_beir(args.dataset, target)
    elif spec["kind"] == "beir-hf":
        provenance = download_beir_hf(args.dataset, target)
    else:
        provenance = download_litsearch(target)
    manifest = {"dataset": args.dataset, **spec, **provenance, **summarize(target)}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: manifest[key] for key in ("documents", "queries", "qrels")}, indent=2))
    print(f"{args.dataset} is ready: {target}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Download cancelled")
