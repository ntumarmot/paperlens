from __future__ import annotations

from pathlib import Path

from paperlens.models import DatasetBundle, Document, Query, SearchHit
from paperlens.service import PaperLensService


class FakeDenseRetriever:
    def __init__(self, documents):
        self.documents = documents

    def search(self, query, *, top_k=10):
        return [
            SearchHit(
                document=document,
                score=1 / rank,
                rank=rank,
                method="dense",
                component_scores={"dense": 1 / rank},
            )
            for rank, document in enumerate(reversed(self.documents), start=1)
        ][:top_k]


def test_service_hybrid_returns_requested_number(tmp_path):
    documents = [
        Document("d1", "Aspirin", "platelet aggregation"),
        Document("d2", "Plant", "photosynthesis"),
        Document("d3", "Medicine", "aspirin mechanism"),
    ]
    dataset = DatasetBundle(
        name="test",
        root=Path(tmp_path),
        documents=documents,
        queries=[Query("q1", "aspirin")],
        qrels={"q1": {"d1": 1}},
    )
    service = PaperLensService(
        dataset,
        cache_dir=tmp_path,
        dense_retriever=FakeDenseRetriever(documents),
    )
    response = service.search("aspirin", method="hybrid", top_k=2)
    assert len(response.hits) == 2
    assert all(hit.method == "hybrid" for hit in response.hits)
    assert response.latency_ms >= 0


def test_service_uses_configured_rrf_parameters(tmp_path):
    documents = [
        Document("d1", "Aspirin", "platelet aggregation"),
        Document("d2", "Plant", "photosynthesis"),
        Document("d3", "Medicine", "aspirin mechanism"),
    ]
    dataset = DatasetBundle(
        name="test",
        root=Path(tmp_path),
        documents=documents,
        queries=[Query("q1", "aspirin")],
        qrels={"q1": {"d1": 1}},
    )
    service = PaperLensService(
        dataset,
        cache_dir=tmp_path,
        dense_retriever=FakeDenseRetriever(documents),
        rrf_k=1,
        rrf_weights=(1.0, 0.0),
    )
    hybrid = service.search("aspirin", method="hybrid", top_k=3)
    bm25 = service.search("aspirin", method="bm25", top_k=3)
    # A zero dense weight must reproduce the BM25 order exactly.
    assert [hit.document.doc_id for hit in hybrid.hits] == [
        hit.document.doc_id for hit in bm25.hits
    ]
    assert hybrid.hits[0].score == 1.0 / (1 + 1)
