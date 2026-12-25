"""A compact BM25 implementation with per-term explanations."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from paperlens.models import Document, SearchHit
from paperlens.text import STOPWORDS, best_matching_sentence, tokenize


class BM25Retriever:
    def __init__(self, documents: Sequence[Document], *, k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("BM25 至少需要一份文件")
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("k1 必須大於 0，b 必須介於 0 和 1")

        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(document.searchable_text) for document in self.documents]
        self.term_frequencies = [Counter(tokens) for tokens in self.doc_tokens]
        self.index_by_id = {document.doc_id: i for i, document in enumerate(self.documents)}
        self.doc_lengths = np.asarray([len(tokens) for tokens in self.doc_tokens], dtype=np.float64)
        self.average_doc_length = float(self.doc_lengths.mean()) or 1.0

        document_frequency: Counter[str] = Counter()
        for counts in self.term_frequencies:
            document_frequency.update(counts.keys())
        count = len(self.documents)
        self.idf = {
            term: math.log(1.0 + (count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def _term_contribution(self, term: str, doc_index: int) -> float:
        frequency = self.term_frequencies[doc_index].get(term, 0)
        if frequency == 0:
            return 0.0
        length_ratio = self.doc_lengths[doc_index] / self.average_doc_length
        denominator = frequency + self.k1 * (1.0 - self.b + self.b * length_ratio)
        return self.idf.get(term, 0.0) * (frequency * (self.k1 + 1.0)) / denominator

    def score_document(self, query: str, doc_id: str) -> float:
        """BM25 score of a single document, e.g. one outside the candidate pool."""

        doc_index = self.index_by_id.get(doc_id)
        if doc_index is None:
            return 0.0
        return sum(self._term_contribution(term, doc_index) for term in set(tokenize(query)))

    def score(self, query: str) -> np.ndarray:
        query_terms = set(tokenize(query))
        scores = np.zeros(len(self.documents), dtype=np.float64)
        for doc_index in range(len(self.documents)):
            scores[doc_index] = sum(
                self._term_contribution(term, doc_index) for term in query_terms
            )
        return scores

    def search(self, query: str, *, top_k: int = 10) -> list[SearchHit]:
        if not query.strip():
            return []
        scores = self.score(query)
        limit = min(max(top_k, 1), len(self.documents))
        # Documents without any query term score 0; their relative order would be
        # arbitrary, so they are not returned (and cannot earn RRF votes).
        indices = [i for i in np.argsort(-scores, kind="stable")[:limit] if scores[i] > 0]
        query_terms = set(tokenize(query))
        hits: list[SearchHit] = []
        for rank, doc_index in enumerate(indices, start=1):
            document = self.documents[int(doc_index)]
            contributions = {
                term: self._term_contribution(term, int(doc_index)) for term in query_terms
            }
            matched_terms = [
                term
                for term, contribution in sorted(
                    contributions.items(), key=lambda item: item[1], reverse=True
                )
                # Stopwords still count toward the score (IDF keeps them tiny), but
                # listing "the" or "of" as a reason for the match explains nothing.
                if contribution > 0 and term not in STOPWORDS
            ]
            hits.append(
                SearchHit(
                    document=document,
                    score=float(scores[doc_index]),
                    rank=rank,
                    method="bm25",
                    component_scores={"bm25": float(scores[doc_index])},
                    matched_terms=matched_terms[:8],
                    best_sentence=best_matching_sentence(document.abstract, query),
                )
            )
        return hits
