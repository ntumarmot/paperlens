"""Conservative pseudo-relevance feedback for optional query expansion."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from paperlens.models import SearchHit
from paperlens.text import STOPWORDS, tokenize


def expand_query(
    query: str,
    hits: Sequence[SearchHit],
    *,
    feedback_docs: int = 3,
    expansion_terms: int = 3,
) -> tuple[str, list[str]]:
    """Add frequent, discriminative terms from top-ranked documents.

    The expansion is intentionally small. It is a retrieval experiment, not a
    claim that the added terms preserve the user's meaning.
    """

    original = set(tokenize(query))
    selected_hits = list(hits[:feedback_docs])
    if not selected_hits or expansion_terms <= 0:
        return query, []

    document_counts: Counter[str] = Counter()
    total_counts: Counter[str] = Counter()
    for hit in selected_hits:
        tokens = [
            token
            for token in tokenize(hit.document.searchable_text)
            if token not in STOPWORDS and token not in original and len(token) > 2
        ]
        total_counts.update(tokens)
        document_counts.update(set(tokens))

    scored_terms = []
    for term, frequency in total_counts.items():
        coverage = document_counts[term]
        score = math.log1p(frequency) * (1.0 + coverage / len(selected_hits))
        scored_terms.append((score, term))
    scored_terms.sort(key=lambda item: (-item[0], item[1]))
    additions = [term for _, term in scored_terms[:expansion_terms]]
    return " ".join([query, *additions]).strip(), additions
