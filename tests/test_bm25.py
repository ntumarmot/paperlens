from paperlens.bm25 import BM25Retriever
from paperlens.models import Document


def test_bm25_ranks_exact_match_first():
    documents = [
        Document("d1", "Platelet response", "Aspirin inhibits platelet aggregation."),
        Document("d2", "Plant growth", "Sunlight supports photosynthesis."),
    ]
    hits = BM25Retriever(documents).search("aspirin platelet", top_k=2)
    assert hits[0].document.doc_id == "d1"
    # d2 shares no query term, so it is not ranked at all.
    assert len(hits) == 1
    assert set(hits[0].matched_terms) == {"aspirin", "platelet"}


def test_bm25_empty_query_returns_no_hits():
    documents = [Document("d1", "Title", "Text")]
    assert BM25Retriever(documents).search("   ") == []


def test_bm25_does_not_rank_documents_without_query_terms():
    from paperlens.bm25 import BM25Retriever
    from paperlens.models import Document

    documents = [
        Document("d1", "Aspirin", "platelet aggregation"),
        Document("d2", "Plants", "photosynthesis in leaves"),
        Document("d3", "Sleep", "reaction time"),
    ]
    hits = BM25Retriever(documents).search("aspirin", top_k=3)
    assert [hit.document.doc_id for hit in hits] == ["d1"]


def test_bm25_matched_terms_skip_stopwords():
    documents = [
        Document("d1", "Platelet response", "The aspirin dose inhibits platelet aggregation."),
        Document("d2", "Plant growth", "Sunlight supports photosynthesis of the leaf."),
    ]
    retriever = BM25Retriever(documents)
    hit = retriever.search("the aspirin of platelet", top_k=2)[0]
    assert hit.document.doc_id == "d1"
    assert set(hit.matched_terms) == {"aspirin", "platelet"}
