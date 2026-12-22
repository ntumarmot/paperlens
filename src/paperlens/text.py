"""Small, deterministic text helpers shared by all retrieval methods."""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "with",
}


def tokenize(text: str, *, remove_stopwords: bool = False) -> list[str]:
    """Convert text to lowercase English word tokens.

    Hyphenated biomedical expressions such as ``T-cell`` stay as one token.
    """

    tokens = [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]
    if remove_stopwords:
        return [token for token in tokens if token not in STOPWORDS]
    return tokens


def split_sentences(text: str) -> list[str]:
    return [sentence.strip() for sentence in SENTENCE_BOUNDARY.split(text) if sentence.strip()]


def best_matching_sentence(text: str, query: str) -> str:
    """Return the sentence with the largest query-term overlap.

    Returns an empty string when no sentence shares a query term, so that a
    semantically retrieved document is never shown with an arbitrary
    sentence. This is an explanation aid, not a factual entailment judgment.
    """

    query_terms = set(tokenize(query, remove_stopwords=True))
    sentences = split_sentences(text)

    def sentence_score(sentence: str) -> tuple[float, int]:
        counts = Counter(tokenize(sentence, remove_stopwords=True))
        overlap = sum(1.0 + math.log(counts[term]) for term in query_terms if counts[term])
        return overlap, -len(sentence)

    if not sentences:
        return ""
    best = max(sentences, key=sentence_score)
    return best if sentence_score(best)[0] > 0 else ""


def normalize_title(title: str) -> str:
    return " ".join(tokenize(title))
