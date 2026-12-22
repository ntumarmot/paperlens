"""Application service that connects retrievers, expansion, and evaluation."""

from __future__ import annotations

import time
from pathlib import Path

from paperlens.bm25 import BM25Retriever
from paperlens.dense import DEFAULT_MODEL, DenseModelError, DenseRetriever
from paperlens.hybrid import reciprocal_rank_fusion
from paperlens.models import DatasetBundle, RetrievalMethod, SearchResponse
from paperlens.query_expansion import expand_query

# RRF defaults; see scripts/compare_dense_models.py and results/dense_model_comparison.json.
DEFAULT_RRF_K = 1  # tuned with DEFAULT_MODEL on SciFact train qrels (nDCG@10)
DEFAULT_RRF_WEIGHTS: tuple[float, float] = (1.0, 3.0)  # (BM25, Dense)


class PaperLensService:
    def __init__(
        self,
        dataset: DatasetBundle,
        *,
        cache_dir: str | Path,
        dense_model: str = DEFAULT_MODEL,
        dense_retriever: DenseRetriever | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        rrf_weights: tuple[float, float] = DEFAULT_RRF_WEIGHTS,
    ):
        self.dataset = dataset
        self.bm25 = BM25Retriever(dataset.documents)
        self._cache_dir = Path(cache_dir)
        self._dense_model = dense_model
        self._dense = dense_retriever
        self.rrf_k = rrf_k
        self.rrf_weights = rrf_weights

    @property
    def dense(self) -> DenseRetriever:
        if self._dense is None:
            self._dense = DenseRetriever(
                self.dataset.documents,
                cache_dir=self._cache_dir,
                model_name=self._dense_model,
            )
        return self._dense

    def search(
        self,
        query: str,
        *,
        method: RetrievalMethod = "hybrid",
        top_k: int = 10,
        use_expansion: bool = False,
        expansion_terms: int = 3,
    ) -> SearchResponse:
        query = query.strip()
        if not query:
            return SearchResponse(query="", method=method, hits=[], latency_ms=0.0)

        started = time.perf_counter()
        notices: list[str] = []
        expanded_query: str | None = None
        retrieval_query = query

        if use_expansion:
            feedback_hits = self.bm25.search(query, top_k=3)
            retrieval_query, additions = expand_query(
                query, feedback_hits, expansion_terms=expansion_terms
            )
            if additions:
                expanded_query = retrieval_query
                notices.append("查詢擴展加入：" + "、".join(additions))

        pool_size = min(max(top_k * 4, 50), len(self.dataset.documents))
        if method == "bm25":
            hits = self.bm25.search(retrieval_query, top_k=top_k)
        elif method == "dense":
            hits = self.dense.search(retrieval_query, top_k=top_k)
        elif method == "hybrid":
            lexical_hits = self.bm25.search(retrieval_query, top_k=pool_size)
            semantic_hits = self.dense.search(retrieval_query, top_k=pool_size)
            hits = reciprocal_rank_fusion(
                [lexical_hits, semantic_hits],
                top_k=top_k,
                k=self.rrf_k,
                weights=list(self.rrf_weights),
            )
            lexical_by_id = {hit.document.doc_id: hit for hit in lexical_hits}
            for hit in hits:
                lexical = lexical_by_id.get(hit.document.doc_id)
                if lexical:
                    hit.matched_terms = lexical.matched_terms
                hit.best_sentence = (lexical or hit).best_sentence
        else:
            raise ValueError(f"未知檢索方法：{method}")

        elapsed = (time.perf_counter() - started) * 1000
        return SearchResponse(
            query=query,
            method=method,
            hits=hits,
            latency_ms=elapsed,
            expanded_query=expanded_query,
            notices=notices,
        )

    def warm_dense_index(self) -> Path:
        self.dense.build_index()
        return self.dense.cache_path


__all__ = ["DenseModelError", "PaperLensService"]
