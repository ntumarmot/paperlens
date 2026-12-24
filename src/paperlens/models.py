"""Shared data structures used by loaders, retrievers, evaluation, and UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

RetrievalMethod = Literal["bm25", "dense", "hybrid"]


@dataclass(frozen=True, slots=True)
class Document:
    """One searchable paper record."""

    doc_id: str
    title: str
    abstract: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def searchable_text(self) -> str:
        if not self.title:
            return self.abstract
        return f"{self.title}. {self.abstract}".strip()

    @property
    def display_title(self) -> str:
        return self.title or "Untitled document"


@dataclass(frozen=True, slots=True)
class Query:
    query_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SearchHit:
    document: Document
    score: float
    rank: int = 0
    method: RetrievalMethod = "bm25"
    component_scores: dict[str, float] = field(default_factory=dict)
    matched_terms: list[str] = field(default_factory=list)
    best_sentence: str = ""


@dataclass(slots=True)
class SearchResponse:
    query: str
    method: RetrievalMethod
    hits: list[SearchHit]
    latency_ms: float
    expanded_query: str | None = None
    notices: list[str] = field(default_factory=list)
    # Highest dense cosine similarity between the original query and any
    # document; None when the relevance check is off or the model is missing.
    top_dense_score: float | None = None
    relevance_threshold: float | None = None

    @property
    def low_confidence(self) -> bool:
        """True when even the closest document is semantically far from the query."""

        if self.top_dense_score is None or self.relevance_threshold is None:
            return False
        return self.top_dense_score < self.relevance_threshold


@dataclass(slots=True)
class DatasetBundle:
    name: str
    root: Path
    documents: list[Document]
    queries: list[Query]
    qrels: dict[str, dict[str, int]]
    split: str = "test"

    @property
    def query_by_id(self) -> dict[str, Query]:
        return {query.query_id: query for query in self.queries}
