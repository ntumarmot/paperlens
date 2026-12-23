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
    # A zero dense weight must reproduce the BM25 order exactly; documents
    # only the dense ranker returned come after them with a score of 0.
    assert [hit.document.doc_id for hit in hybrid.hits][: len(bm25.hits)] == [
        hit.document.doc_id for hit in bm25.hits
    ]
    assert hybrid.hits[0].score == 1.0 / (1 + 1)


class LowScoreDenseRetriever(FakeDenseRetriever):
    def search(self, query, *, top_k=10):
        hits = super().search(query, top_k=top_k)
        for hit in hits:
            hit.score = 0.4 / hit.rank
        return hits


def _relevance_service(tmp_path, dense, **kwargs):
    documents = [
        Document("d1", "Aspirin", "platelet aggregation"),
        Document("d2", "Plant", "photosynthesis"),
    ]
    dataset = DatasetBundle(
        name="test",
        root=Path(tmp_path),
        documents=documents,
        queries=[Query("q1", "aspirin")],
        qrels={"q1": {"d1": 1}},
    )
    return PaperLensService(
        dataset, cache_dir=tmp_path, dense_retriever=dense(documents), **kwargs
    )


def test_relevance_check_flags_low_similarity(tmp_path):
    service = _relevance_service(tmp_path, LowScoreDenseRetriever, relevance_threshold=0.6)
    for method in ("bm25", "dense", "hybrid"):
        response = service.search("aspirin", method=method, top_k=2)
        assert response.top_dense_score == 0.4
        assert response.relevance_threshold == 0.6
        assert response.low_confidence


def test_relevance_threshold_can_be_overridden_or_disabled(tmp_path):
    service = _relevance_service(tmp_path, LowScoreDenseRetriever, relevance_threshold=0.6)
    relaxed = service.search("aspirin", top_k=2, relevance_threshold=0.3)
    assert relaxed.relevance_threshold == 0.3
    assert not relaxed.low_confidence

    disabled = service.search("aspirin", top_k=2, check_relevance=False)
    assert disabled.top_dense_score is None
    assert not disabled.low_confidence


def test_relevance_check_passes_for_close_match(tmp_path):
    service = _relevance_service(tmp_path, FakeDenseRetriever, relevance_threshold=0.6)
    response = service.search("aspirin", top_k=2)
    assert response.top_dense_score == 1.0
    assert not response.low_confidence


def test_hybrid_records_why_bm25_missed_a_document(tmp_path):
    service = _relevance_service(tmp_path, FakeDenseRetriever)
    hits = {hit.document.doc_id: hit for hit in service.search("aspirin", top_k=2).hits}
    # d2 ("Plant / photosynthesis") shares no term with the query.
    assert hits["d2"].component_scores["bm25_outside"] == 0.0
    assert hits["d2"].component_scores["pool_size"] == 2.0
    assert "bm25_outside" not in hits["d1"].component_scores
