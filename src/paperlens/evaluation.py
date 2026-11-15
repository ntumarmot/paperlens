"""Repeatable evaluation over the qrels included with a dataset."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from paperlens.metrics import evaluate_rankings
from paperlens.models import RetrievalMethod
from paperlens.service import PaperLensService


@dataclass(slots=True)
class EvaluationResult:
    method: str
    metrics: dict[str, float]
    rankings: dict[str, list[str]]


def evaluate_method(
    service: PaperLensService,
    method: RetrievalMethod,
    *,
    top_k: int = 10,
    use_expansion: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> EvaluationResult:
    rankings: dict[str, list[str]] = {}
    eligible_queries = [
        query for query in service.dataset.queries if query.query_id in service.dataset.qrels
    ]
    for index, query in enumerate(eligible_queries, start=1):
        response = service.search(
            query.text,
            method=method,
            top_k=top_k,
            use_expansion=use_expansion,
        )
        rankings[query.query_id] = [hit.document.doc_id for hit in response.hits]
        if progress:
            progress(index, len(eligible_queries))

    metrics = evaluate_rankings(
        rankings,
        service.dataset.qrels,
        k_values=tuple(sorted({5, top_k})),
    )
    # Rankings are intentionally truncated for an interactive demo, so label
    # MAP and MRR with the evaluated depth instead of implying full-corpus MAP.
    metrics[f"MAP@{top_k}"] = metrics.pop("MAP")
    metrics[f"MRR@{top_k}"] = metrics.pop("MRR")
    label = method.upper() + (" + PRF" if use_expansion else "")
    return EvaluationResult(method=label, metrics=metrics, rankings=rankings)


def evaluate_methods(
    service: PaperLensService,
    methods: Sequence[RetrievalMethod] = ("bm25", "dense", "hybrid"),
    *,
    top_k: int = 10,
) -> list[EvaluationResult]:
    return [evaluate_method(service, method, top_k=top_k) for method in methods]
