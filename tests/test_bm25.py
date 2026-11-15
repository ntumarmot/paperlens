from paperlens.bm25 import BM25Retriever
from paperlens.models import Document


def test_bm25_ranks_exact_match_first():
    documents = [
        Document("d1", "Platelet response", "Aspirin inhibits platelet aggregation."),
        Document("d2", "Plant growth", "Sunlight supports photosynthesis."),
    ]
    hits = BM25Retriever(documents).search("aspirin platelet", top_k=2)
    assert hits[0].document.doc_id == "d1"
    assert hits[0].score > hits[1].score
    assert set(hits[0].matched_terms) == {"aspirin", "platelet"}


def test_bm25_empty_query_returns_no_hits():
    documents = [Document("d1", "Title", "Text")]
    assert BM25Retriever(documents).search("   ") == []
