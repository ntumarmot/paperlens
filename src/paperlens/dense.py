"""Sentence-Transformer retrieval with deterministic on-disk embedding cache."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from paperlens.models import Document, SearchHit
from paperlens.text import best_matching_sentence

DEFAULT_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"


class DenseModelError(RuntimeError):
    """Raised when a sentence-transformer model cannot be loaded."""


def _document_fingerprint(documents: Sequence[Document], model_name: str) -> str:
    digest = hashlib.sha256(model_name.encode("utf-8"))
    for document in documents:
        digest.update(document.doc_id.encode("utf-8"))
        digest.update(document.searchable_text.encode("utf-8"))
    return digest.hexdigest()[:16]


class DenseRetriever:
    def __init__(
        self,
        documents: Sequence[Document],
        *,
        cache_dir: str | Path,
        model_name: str = DEFAULT_MODEL,
        model: Any | None = None,
    ):
        if not documents:
            raise ValueError("Dense retriever 至少需要一份文件")
        self.documents = list(documents)
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = model
        self._embeddings: np.ndarray | None = None

    @property
    def model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:  # model download and native backends fail in many ways
                raise DenseModelError(
                    f"無法載入語意模型 {self.model_name}。請先執行 scripts/prepare_demo.py。"
                ) from exc
        return self._model

    @property
    def fingerprint(self) -> str:
        return _document_fingerprint(self.documents, self.model_name)

    @property
    def cache_path(self) -> Path:
        safe_model_name = self.model_name.replace("/", "--")
        return self.cache_dir / f"{safe_model_name}-{self.fingerprint}.npz"

    def build_index(self, *, force: bool = False, batch_size: int = 64) -> np.ndarray:
        if self._embeddings is not None and not force:
            return self._embeddings
        if self.cache_path.exists() and not force:
            with np.load(self.cache_path, allow_pickle=False) as stored:
                embeddings = stored["embeddings"]
                metadata = json.loads(str(stored["metadata"].item()))
            if metadata.get("fingerprint") == self.fingerprint:
                self._embeddings = embeddings.astype(np.float32, copy=False)
                return self._embeddings

        texts = [document.searchable_text for document in self.documents]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 100,
        )
        self._embeddings = np.asarray(embeddings, dtype=np.float32)
        metadata = json.dumps(
            {"fingerprint": self.fingerprint, "model": self.model_name, "count": len(texts)}
        )
        np.savez_compressed(self.cache_path, embeddings=self._embeddings, metadata=metadata)
        return self._embeddings

    def search(self, query: str, *, top_k: int = 10) -> list[SearchHit]:
        if not query.strip():
            return []
        embeddings = self.build_index()
        query_embedding = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )[0]
        scores = embeddings @ np.asarray(query_embedding, dtype=np.float32)
        limit = min(max(top_k, 1), len(self.documents))
        indices = np.argsort(-scores, kind="stable")[:limit]
        return [
            SearchHit(
                document=self.documents[int(doc_index)],
                score=float(scores[doc_index]),
                rank=rank,
                method="dense",
                component_scores={"dense": float(scores[doc_index])},
                best_sentence=best_matching_sentence(
                    self.documents[int(doc_index)].abstract, query
                ),
            )
            for rank, doc_index in enumerate(indices, start=1)
        ]
