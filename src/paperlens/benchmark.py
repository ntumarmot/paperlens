"""Batch retrieval for offline benchmarks on corpora far larger than SciFact.

The interactive retrievers score one query at a time in Python, which is fine
for a demo but too slow for 64k documents x hundreds of queries. This module
reproduces the same scoring (same tokenizer, BM25 formula, document text,
model prefixes and RRF formula) with sparse/dense matrix operations, and
caches document embeddings in resumable chunks.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy import sparse

from paperlens.dense import MODEL_PREFIXES, _document_fingerprint
from paperlens.metrics import (
    average_precision,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from paperlens.models import Document
from paperlens.text import tokenize

Ranking = list[tuple[str, float]]
Run = dict[str, Ranking]


def select_device() -> str:
    """Best available torch backend: CUDA, then Apple MPS, then CPU."""

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class SparseBM25:
    """Same scores as :class:`paperlens.bm25.BM25Retriever`, computed in batches."""

    def __init__(self, documents: Sequence[Document], *, k1: float = 1.5, b: float = 0.75):
        self.doc_ids = [document.doc_id for document in documents]
        vocabulary: dict[str, int] = {}
        rows, cols, counts = [], [], []
        lengths = np.zeros(len(documents), dtype=np.float64)
        for doc_index, document in enumerate(documents):
            tokens = tokenize(document.searchable_text)
            lengths[doc_index] = len(tokens)
            frequencies: dict[int, int] = {}
            for token in tokens:
                term = vocabulary.setdefault(token, len(vocabulary))
                frequencies[term] = frequencies.get(term, 0) + 1
            rows.extend([doc_index] * len(frequencies))
            cols.extend(frequencies.keys())
            counts.extend(frequencies.values())
        self.vocabulary = vocabulary
        tf = np.asarray(counts, dtype=np.float64)
        rows_array = np.asarray(rows, dtype=np.int64)
        cols_array = np.asarray(cols, dtype=np.int64)
        count = len(documents)
        document_frequency = np.bincount(cols_array, minlength=len(vocabulary))
        idf = np.log(1.0 + (count - document_frequency + 0.5) / (document_frequency + 0.5))
        average_length = float(lengths.mean()) or 1.0
        denominator = tf + k1 * (1.0 - b + b * lengths[rows_array] / average_length)
        weights = idf[cols_array] * tf * (k1 + 1.0) / denominator
        # term x document, so that a query's score is a sum of a few rows.
        self.weights = sparse.csr_matrix(
            (weights, (cols_array, rows_array)), shape=(len(vocabulary), count)
        )

    def score_batch(self, queries: Sequence[str]) -> np.ndarray:
        rows, cols = [], []
        for query_index, query in enumerate(queries):
            terms = {self.vocabulary[t] for t in tokenize(query) if t in self.vocabulary}
            rows.extend([query_index] * len(terms))
            cols.extend(terms)
        indicator = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(len(queries), len(self.vocabulary))
        )
        return np.asarray((indicator @ self.weights).todense())

    def search(self, queries: Mapping[str, str], *, depth: int, exclude_self: bool = True) -> Run:
        """Top ``depth`` documents with a positive score, ties broken by corpus order."""

        query_ids = list(queries)
        run: Run = {}
        for start in range(0, len(query_ids), 64):
            batch = query_ids[start : start + 64]
            scores = self.score_batch([queries[qid] for qid in batch])
            for row, qid in zip(scores, batch, strict=True):
                order = np.argsort(-row, kind="stable")
                ranking: Ranking = []
                for doc_index in order:
                    if row[doc_index] <= 0 or len(ranking) == depth:
                        break
                    doc_id = self.doc_ids[doc_index]
                    if exclude_self and doc_id == qid:
                        continue
                    ranking.append((doc_id, float(row[doc_index])))
                run[qid] = ranking
        return run


def model_revision(model_name: str) -> str:
    """Commit hash of the model on the Hugging Face Hub (cached locally after first call)."""

    from huggingface_hub import HfApi

    return HfApi().model_info(model_name).sha


def load_model(model_name: str, *, revision: str, device: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, revision=revision, device=device)


def embedding_cache_dir(
    cache_root: Path, dataset: str, model_name: str, revision: str, documents: Sequence[Document]
) -> Path:
    document_prefix = MODEL_PREFIXES.get(model_name, ("", ""))[1]
    fingerprint = _document_fingerprint(documents, model_name, document_prefix)
    slug = f"{model_name.replace('/', '--')}--{revision[:10]}--{fingerprint}"
    return cache_root / dataset / slug


def encode_corpus(
    model,
    model_name: str,
    documents: Sequence[Document],
    cache_dir: Path,
    *,
    batch_size: int = 64,
    chunk_size: int = 4096,
    log: Callable[[str], None] = print,
) -> tuple[np.ndarray, dict]:
    """Normalized document embeddings, resumable chunk by chunk.

    Texts are encoded longest-first so that batches have similar lengths;
    every finished chunk is saved, so an interrupted run resumes where it left.
    """

    final_path = cache_dir / "embeddings.npy"
    info_path = cache_dir / "info.json"
    if final_path.exists() and info_path.exists():
        return np.load(final_path), json.loads(info_path.read_text())

    cache_dir.mkdir(parents=True, exist_ok=True)
    document_prefix = MODEL_PREFIXES.get(model_name, ("", ""))[1]
    texts = [document_prefix + document.searchable_text for document in documents]
    order = np.argsort([-len(text) for text in texts], kind="stable")
    chunks = math.ceil(len(texts) / chunk_size)
    encoded_seconds = 0.0
    encoded_docs = 0
    for chunk in range(chunks):
        chunk_path = cache_dir / f"chunk-{chunk:05d}.npy"
        if chunk_path.exists():
            continue
        indices = order[chunk * chunk_size : (chunk + 1) * chunk_size]
        started = time.perf_counter()
        vectors = model.encode(
            [texts[i] for i in indices],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        elapsed = time.perf_counter() - started
        np.save(chunk_path, np.asarray(vectors, dtype=np.float32))
        encoded_seconds += elapsed
        encoded_docs += len(indices)
        rate = encoded_docs / encoded_seconds
        # Chunks are longest-first, so this estimate is pessimistic.
        remaining = sum(
            1 for c in range(chunk + 1, chunks) if not (cache_dir / f"chunk-{c:05d}.npy").exists()
        )
        log(
            f"  chunk {chunk + 1}/{chunks}: {len(indices) / elapsed:.0f} docs/s, "
            f"ETA <= {remaining * chunk_size / rate / 60:.1f} min"
        )

    ordered = np.concatenate(
        [np.load(cache_dir / f"chunk-{chunk:05d}.npy") for chunk in range(chunks)]
    )
    embeddings = np.empty_like(ordered)
    embeddings[order] = ordered
    info = {
        "model": model_name,
        "documents": len(documents),
        "dim": int(embeddings.shape[1]),
        "max_seq_length": int(getattr(model, "max_seq_length", 0) or 0),
        "encode_seconds_this_session": round(encoded_seconds, 1),
        "docs_per_second_this_session": round(encoded_docs / encoded_seconds, 1)
        if encoded_seconds
        else None,
    }
    np.save(final_path, embeddings)
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    for chunk in range(chunks):
        (cache_dir / f"chunk-{chunk:05d}.npy").unlink()
    return embeddings, info


def encode_queries(model, model_name: str, texts: Sequence[str], *, batch_size: int = 64):
    query_prefix = MODEL_PREFIXES.get(model_name, ("", ""))[0]
    return np.asarray(
        model.encode(
            [query_prefix + text for text in texts],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )


def dense_search(
    query_ids: Sequence[str],
    query_embeddings: np.ndarray,
    doc_ids: Sequence[str],
    doc_embeddings: np.ndarray,
    *,
    depth: int,
    exclude_self: bool = True,
) -> Run:
    run: Run = {}
    position = {doc_id: i for i, doc_id in enumerate(doc_ids)}
    for start in range(0, len(query_ids), 128):
        batch = list(query_ids[start : start + 128])
        scores = query_embeddings[start : start + 128] @ doc_embeddings.T
        for row, qid in zip(scores, batch, strict=True):
            if exclude_self and qid in position:
                row[position[qid]] = -np.inf
            limit = min(depth, len(doc_ids))
            top = np.argpartition(-row, limit - 1)[:limit]
            top = top[np.lexsort((top, -row[top]))]
            run[qid] = [(doc_ids[i], float(row[i])) for i in top if np.isfinite(row[i])]
    return run


def rrf(runs: Sequence[Run], *, k: float, weights: Sequence[float], depth: int) -> Run:
    """Weighted RRF with the same score and tie-break as :func:`paperlens.hybrid`."""

    fused: Run = {}
    for qid in runs[0]:
        scores: dict[str, float] = {}
        for run, weight in zip(runs, weights, strict=True):
            for position, (doc_id, _) in enumerate(run.get(qid, []), start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + position)
        ordered = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:depth]
        fused[qid] = [(doc_id, scores[doc_id]) for doc_id in ordered]
    return fused


def per_query_metrics(
    run: Run,
    qrels: Mapping[str, Mapping[str, int]],
    *,
    cutoff: int = 10,
    recall_ks: Sequence[int] = (5, 10, 20, 50, 100),
) -> dict[str, dict[str, float]]:
    """Metrics per query, for every query with at least one relevant document.

    MAP and MRR are computed on the top ``cutoff`` list (MAP@k divides by all
    relevant documents, like trec_eval's map_cut). A query missing from the
    run counts as zero instead of being dropped.
    """

    table: dict[str, dict[str, float]] = {}
    for qid, judgments in qrels.items():
        if not any(score > 0 for score in judgments.values()):
            continue
        ranked = [doc_id for doc_id, _ in run.get(qid, [])]
        top = ranked[:cutoff]
        row = {
            f"MAP@{cutoff}": average_precision(top, judgments),
            f"MRR@{cutoff}": reciprocal_rank(top, judgments),
            f"P@{cutoff}": precision_at_k(ranked, judgments, cutoff),
            f"nDCG@{cutoff}": ndcg_at_k(ranked, judgments, cutoff),
        }
        for k in recall_ks:
            row[f"Recall@{k}"] = recall_at_k(ranked, judgments, k)
        table[qid] = row
    return table


def aggregate(table: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    if not table:
        return {"queries": 0.0}
    keys = next(iter(table.values())).keys()
    summary = {key: float(np.mean([row[key] for row in table.values()])) for key in keys}
    summary["queries"] = float(len(table))
    return summary


def paired_bootstrap(
    a: Mapping[str, Mapping[str, float]],
    b: Mapping[str, Mapping[str, float]],
    metric: str,
    *,
    samples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Mean difference a - b with a 95% percentile bootstrap interval over queries."""

    query_ids = sorted(set(a) & set(b))
    differences = np.asarray([a[q][metric] - b[q][metric] for q in query_ids])
    rng = np.random.default_rng(seed)
    means = differences[rng.integers(0, len(differences), (samples, len(differences)))].mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "diff": float(differences.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_le_0": float((means <= 0).mean()),
    }


def write_trec_run(run: Run, path: Path, tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for qid, ranking in run.items():
            for rank, (doc_id, score) in enumerate(ranking, start=1):
                handle.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {tag}\n")


def read_trec_run(path: Path) -> Run:
    run: Run = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            qid, _, doc_id, _, score, _ = line.split()
            run.setdefault(qid, []).append((doc_id, float(score)))
    return run
