import pytest

from paperlens.metrics import (
    average_precision,
    evaluate_rankings,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_metrics_for_small_ranking():
    ranking = ["d2", "d1", "d3"]
    qrels = {"d1": 1, "d3": 1}
    assert recall_at_k(ranking, qrels, 2) == 0.5
    assert precision_at_k(ranking, qrels, 2) == 0.5
    assert reciprocal_rank(ranking, qrels) == 0.5
    assert average_precision(ranking, qrels) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert 0 < ndcg_at_k(ranking, qrels, 3) < 1


def test_evaluate_rankings_ignores_queries_without_relevant_documents():
    results = evaluate_rankings(
        {"q1": ["d1"], "q2": ["d2"]},
        {"q1": {"d1": 1}, "q2": {"d2": 0}},
        k_values=(1,),
    )
    assert results["queries"] == 1
    assert results["MAP"] == 1
    assert results["Recall@1"] == 1
