from paperlens.hybrid import reciprocal_rank_fusion
from paperlens.models import Document, SearchHit


def _hit(doc_id: str, rank: int, method: str) -> SearchHit:
    document = Document(doc_id, doc_id, "")
    return SearchHit(document=document, score=1 / rank, rank=rank, method=method)


def test_rrf_rewards_documents_present_in_both_rankings():
    lexical = [_hit("d1", 1, "bm25"), _hit("d2", 2, "bm25")]
    semantic = [_hit("d2", 1, "dense"), _hit("d3", 2, "dense")]
    fused = reciprocal_rank_fusion([lexical, semantic], top_k=3, k=60)
    assert fused[0].document.doc_id == "d2"
    assert fused[0].component_scores["bm25_rank"] == 2
    assert fused[0].component_scores["dense_rank"] == 1


def test_rrf_tie_is_deterministic():
    fused = reciprocal_rank_fusion(
        [[_hit("b", 1, "bm25")], [_hit("a", 1, "dense")]], top_k=2
    )
    assert [hit.document.doc_id for hit in fused] == ["a", "b"]
