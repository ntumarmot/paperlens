"""Information-retrieval metrics implemented without hidden library defaults."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence


def _relevant(qrels: Mapping[str, int]) -> set[str]:
    return {doc_id for doc_id, score in qrels.items() if score > 0}


def recall_at_k(ranked_ids: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    relevant = _relevant(qrels)
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def precision_at_k(ranked_ids: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    relevant = _relevant(qrels)
    return sum(doc_id in relevant for doc_id in ranked_ids[:k]) / k


def reciprocal_rank(ranked_ids: Sequence[str], qrels: Mapping[str, int]) -> float:
    relevant = _relevant(qrels)
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def average_precision(ranked_ids: Sequence[str], qrels: Mapping[str, int]) -> float:
    relevant = _relevant(qrels)
    if not relevant:
        return 0.0
    found = 0
    total = 0.0
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            found += 1
            total += found / rank
    return total / len(relevant)


def ndcg_at_k(ranked_ids: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    gains = [max(qrels.get(doc_id, 0), 0) for doc_id in ranked_ids[:k]]
    dcg = sum((2**gain - 1) / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))
    ideal = sorted((max(score, 0) for score in qrels.values()), reverse=True)[:k]
    idcg = sum((2**gain - 1) / math.log2(rank + 1) for rank, gain in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def mean(values: Iterable[float]) -> float:
    values_list = list(values)
    return sum(values_list) / len(values_list) if values_list else 0.0


def evaluate_rankings(
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    *,
    k_values: Sequence[int] = (5, 10),
) -> dict[str, float]:
    query_ids = [
        query_id for query_id in rankings if query_id in qrels and _relevant(qrels[query_id])
    ]
    if not query_ids:
        return {"queries": 0.0}

    results: dict[str, float] = {"queries": float(len(query_ids))}
    results["MAP"] = mean(average_precision(rankings[qid], qrels[qid]) for qid in query_ids)
    results["MRR"] = mean(reciprocal_rank(rankings[qid], qrels[qid]) for qid in query_ids)
    for k in k_values:
        results[f"Recall@{k}"] = mean(
            recall_at_k(rankings[qid], qrels[qid], k) for qid in query_ids
        )
        results[f"P@{k}"] = mean(
            precision_at_k(rankings[qid], qrels[qid], k) for qid in query_ids
        )
        results[f"nDCG@{k}"] = mean(ndcg_at_k(rankings[qid], qrels[qid], k) for qid in query_ids)
    return results
