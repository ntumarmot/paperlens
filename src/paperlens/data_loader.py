"""Load BEIR-style corpus, query, and qrels files with validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from paperlens.models import DatasetBundle, Document, Query


class DatasetError(ValueError):
    """Raised when a dataset is present but malformed."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise DatasetError(f"找不到資料檔：{path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{path.name} 第 {line_number} 行不是合法 JSON") from exc
            if not isinstance(value, dict):
                raise DatasetError(f"{path.name} 第 {line_number} 行必須是 JSON object")
            rows.append(value)
    return rows


def _required_text(row: dict[str, Any], key: str, *, path: Path) -> str:
    value = row.get(key)
    if value is None or not str(value).strip():
        raise DatasetError(f"{path.name} 有資料缺少 {key}")
    return str(value).strip()


def _load_qrels(path: Path) -> dict[str, dict[str, int]]:
    if not path.exists():
        raise DatasetError(f"找不到 qrels：{path}")
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        expected = {"query-id", "corpus-id", "score"}
        if not reader.fieldnames or not expected.issubset(reader.fieldnames):
            raise DatasetError(f"{path.name} 欄位必須包含 {sorted(expected)}")
        for row in reader:
            query_id = str(row["query-id"]).strip()
            doc_id = str(row["corpus-id"]).strip()
            try:
                score = int(row["score"])
            except (TypeError, ValueError) as exc:
                raise DatasetError(f"qrels score 必須是整數：{row.get('score')}") from exc
            qrels.setdefault(query_id, {})[doc_id] = score
    return qrels


def load_beir_dataset(
    root: str | Path, *, name: str | None = None, split: str = "test"
) -> DatasetBundle:
    root_path = Path(root).expanduser().resolve()
    corpus_path = root_path / "corpus.jsonl"
    queries_path = root_path / "queries.jsonl"
    qrels_path = root_path / "qrels" / f"{split}.tsv"

    documents: list[Document] = []
    seen_doc_ids: set[str] = set()
    for row in _read_jsonl(corpus_path):
        doc_id = _required_text(row, "_id", path=corpus_path)
        if doc_id in seen_doc_ids:
            raise DatasetError(f"corpus 有重複的 _id：{doc_id}")
        seen_doc_ids.add(doc_id)
        documents.append(
            Document(
                doc_id=doc_id,
                # Kept empty when missing: a placeholder would become searchable text.
                title=str(row.get("title", "")).strip(),
                abstract=str(row.get("text", "")).strip(),
                metadata=row.get("metadata") if isinstance(row.get("metadata"), dict) else {},
            )
        )

    queries: list[Query] = []
    seen_query_ids: set[str] = set()
    for row in _read_jsonl(queries_path):
        query_id = _required_text(row, "_id", path=queries_path)
        if query_id in seen_query_ids:
            raise DatasetError(f"queries 有重複的 _id：{query_id}")
        seen_query_ids.add(query_id)
        queries.append(
            Query(
                query_id=query_id,
                text=_required_text(row, "text", path=queries_path),
                metadata=row.get("metadata") if isinstance(row.get("metadata"), dict) else {},
            )
        )

    qrels = _load_qrels(qrels_path)
    unknown_docs = {doc_id for rels in qrels.values() for doc_id in rels} - seen_doc_ids
    unknown_queries = set(qrels) - seen_query_ids
    if unknown_docs:
        raise DatasetError(f"qrels 指向不存在的文件：{sorted(unknown_docs)[:3]}")
    if unknown_queries:
        raise DatasetError(f"qrels 指向不存在的 query：{sorted(unknown_queries)[:3]}")
    if not documents or not queries:
        raise DatasetError("corpus 與 queries 都不能是空的")

    return DatasetBundle(
        name=name or root_path.name,
        root=root_path,
        documents=documents,
        queries=queries,
        qrels=qrels,
        split=split,
    )


def discover_datasets(project_root: str | Path) -> dict[str, Path]:
    """Datasets present on disk, in menu order; the first one is the default.

    SciFact comes first so it is the default once downloaded; a fresh clone
    without it falls back to the committed demo data. SCIDOCS and LitSearch
    appear only after scripts/download_dataset.py has fetched them.
    """

    project = Path(project_root).resolve()
    candidates = {
        "SciFact（正式資料）": project / "data" / "scifact",
        "SCIDOCS（引用預測）": project / "data" / "scidocs",
        "LitSearch（文獻搜尋）": project / "data" / "litsearch",
        "內建 Demo（小型資料）": project / "data" / "demo",
    }
    return {
        label: path
        for label, path in candidates.items()
        if (path / "corpus.jsonl").exists() and (path / "queries.jsonl").exists()
    }
