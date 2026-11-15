"""Rank fusion utilities."""

from __future__ import annotations

from collections.abc import Sequence

from paperlens.models import SearchHit


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[SearchHit]],
    *,
    top_k: int = 10,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[SearchHit]:
    """Fuse rankings without assuming their raw scores share a scale."""

    if k <= 0:
        raise ValueError("RRF 的 k 必須大於 0")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights 數量必須等於 rankings 數量")

    scores: dict[str, float] = {}
    representatives: dict[str, SearchHit] = {}
    components: dict[str, dict[str, float]] = {}
    for method_index, (ranking, weight) in enumerate(zip(rankings, weights, strict=True)):
        for position, hit in enumerate(ranking, start=1):
            doc_id = hit.document.doc_id
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + position)
            representatives.setdefault(doc_id, hit)
            key = hit.method or f"method_{method_index}"
            components.setdefault(doc_id, {})[f"{key}_rank"] = float(position)
            components[doc_id].update(hit.component_scores)

    ordered_ids = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:top_k]
    fused: list[SearchHit] = []
    for rank, doc_id in enumerate(ordered_ids, start=1):
        source = representatives[doc_id]
        fused.append(
            SearchHit(
                document=source.document,
                score=scores[doc_id],
                rank=rank,
                method="hybrid",
                component_scores=components[doc_id],
                matched_terms=source.matched_terms,
                best_sentence=source.best_sentence,
            )
        )
    return fused
