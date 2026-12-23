from paperlens.text import best_matching_sentence
from paperlens.ui import NO_OVERLAP_NOTE, evidence_box


def test_best_sentence_prefers_query_overlap():
    abstract = "Plants grow in light. Aspirin reduces platelet aggregation in patients."
    assert best_matching_sentence(abstract, "aspirin platelet") == (
        "Aspirin reduces platelet aggregation in patients."
    )


def test_best_sentence_is_empty_without_overlap():
    abstract = "Plants grow. Photosynthesis needs light and water."
    assert best_matching_sentence(abstract, "aspirin platelet") == ""


def test_evidence_box_labels_source_and_handles_missing_sentence():
    html = evidence_box("Aspirin <b>works</b>.")
    assert "依查詢詞重疊選出" in html
    assert "&lt;b&gt;" in html
    assert NO_OVERLAP_NOTE in evidence_box("")


def test_relevance_message_levels():
    from paperlens.ui import relevance_message

    level, text = relevance_message(0.51, 0.60)
    assert level == "warning" and "0.51" in text and "0.60" in text
    assert relevance_message(0.75, 0.60)[0] == "caption"
    assert relevance_message(None, 0.60) is None
    assert relevance_message(0.75, None) is None


def test_order_metrics_groups_families_then_depth():
    from paperlens.ui import order_metrics

    metrics = {
        "queries": 300.0,
        "Recall@5": 0.7,
        "P@5": 0.15,
        "nDCG@5": 0.62,
        "Recall@10": 0.77,
        "P@10": 0.085,
        "nDCG@10": 0.65,
        "MAP@10": 0.6,
        "MRR@10": 0.61,
    }
    assert [name for name, _ in order_metrics(metrics)] == [
        "nDCG@5",
        "nDCG@10",
        "Recall@5",
        "Recall@10",
        "P@5",
        "P@10",
        "MAP@10",
        "MRR@10",
    ]


def test_result_header_labels_scores_by_method():
    from paperlens.models import Document, SearchHit
    from paperlens.ui import result_header

    document = Document("d1", "Golli", "abstract")
    hybrid = SearchHit(
        document=document,
        score=1.5588,
        rank=1,
        method="hybrid",
        component_scores={"bm25": 16.07, "bm25_rank": 16.0, "dense": 0.7705, "dense_rank": 1.0},
    )
    html = result_header(hybrid)
    assert "RRF 分數 1.5588" in html
    assert "BM25 16.07（第 16 名）" in html
    assert "Dense 0.77（第 1 名）" in html

    dense_only = SearchHit(
        document=document,
        score=1.5,
        rank=2,
        method="hybrid",
        component_scores={"dense": 0.7, "dense_rank": 1.0},
    )
    assert "BM25 —（未進候選名單）" in result_header(dense_only)

    no_match = SearchHit(
        document=document,
        score=1.5,
        rank=2,
        method="hybrid",
        component_scores={"dense": 0.7, "dense_rank": 1.0, "bm25_outside": 0.0, "pool_size": 50.0},
    )
    assert "BM25 —（沒有對上任何查詢詞）" in result_header(no_match)

    below_pool = SearchHit(
        document=document,
        score=1.5,
        rank=2,
        method="hybrid",
        component_scores={"dense": 0.7, "dense_rank": 1.0, "bm25_outside": 3.2, "pool_size": 80.0},
    )
    assert "BM25 —（排在第 80 名之後）" in result_header(below_pool)

    bm25_only = SearchHit(
        document=document,
        score=0.5,
        rank=3,
        method="hybrid",
        component_scores={"bm25": 12.0, "bm25_rank": 1.0, "pool_size": 50.0},
    )
    assert "Dense —（排在第 50 名之後）" in result_header(bm25_only)

    bm25 = SearchHit(document=document, score=19.0, rank=1, method="bm25")
    assert "BM25 分數 19.0000" in result_header(bm25)
    assert "pl-score-parts" not in result_header(bm25)
    dense = SearchHit(document=document, score=0.77, rank=1, method="dense")
    assert "Dense 相似度 0.7700" in result_header(dense)
