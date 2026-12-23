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

# Minimum top-1 dense cosine similarity below which the corpus probably has no
# relevant paper. Cosine scales differ between models, so values are per model.
# bge-base: on SciFact train claims only 3.2% fall below 0.60, while off-topic
# claims (education, economics, ...) all scored below 0.59.
RELEVANCE_THRESHOLDS: dict[str, float] = {"BAAI/bge-base-en-v1.5": 0.60}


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
        relevance_threshold: float | None = None,
    ):
        self.dataset = dataset
        self.bm25 = BM25Retriever(dataset.documents)
        self._cache_dir = Path(cache_dir)
        self._dense_model = dense_model
        self._dense = dense_retriever
        self.rrf_k = rrf_k
        self.rrf_weights = rrf_weights
        self.relevance_threshold = (
            relevance_threshold
            if relevance_threshold is not None
            else RELEVANCE_THRESHOLDS.get(dense_model)
        )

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
        check_relevance: bool = True,
        relevance_threshold: float | None = None,
    ) -> SearchResponse:
        """Search the corpus.

        When ``check_relevance`` is on, the response records the best dense
        similarity of the original query, so callers can warn that the corpus
        may contain nothing relevant. ``relevance_threshold`` overrides the
        service default for this call only.
        """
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
        semantic_hits = None
        if method == "bm25":
            hits = self.bm25.search(retrieval_query, top_k=top_k)
        elif method == "dense":
            hits = self.dense.search(retrieval_query, top_k=top_k)
            semantic_hits = hits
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
                else:
                    # Lets the UI tell "no query term matched" apart from
                    # "matched, but ranked below the candidate pool".
                    hit.component_scores["bm25_outside"] = self.bm25.score_document(
                        retrieval_query, hit.document.doc_id
                    )
                hit.component_scores["pool_size"] = float(pool_size)
                hit.best_sentence = (lexical or hit).best_sentence
        else:
            raise ValueError(f"未知檢索方法：{method}")

        top_dense_score = None
        threshold = None
        if check_relevance:
            threshold = (
                relevance_threshold if relevance_threshold is not None else self.relevance_threshold
            )
            if semantic_hits and retrieval_query == query:
                top_dense_score = semantic_hits[0].score
            else:
                try:
                    best = self.dense.search(query, top_k=1)
                    top_dense_score = best[0].score if best else None
                except DenseModelError:
                    notices.append("語意模型無法載入，略過「可能沒有相關論文」的檢查。")

        elapsed = (time.perf_counter() - started) * 1000
        return SearchResponse(
            query=query,
            method=method,
            hits=hits,
            latency_ms=elapsed,
            expanded_query=expanded_query,
            notices=notices,
            top_dense_score=top_dense_score,
            relevance_threshold=threshold,
        )

    def warm_dense_index(self) -> Path:
        self.dense.build_index()
        return self.dense.cache_path


__all__ = ["DenseModelError", "PaperLensService"]
