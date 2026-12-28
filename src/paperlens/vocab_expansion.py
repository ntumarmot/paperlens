"""Expand lay health wording with professional terms from the Consumer Health Vocabulary.

The open-access Consumer Health Vocabulary (CHV) links each UMLS concept to the
words people use for it ("heart attack") and to its professional name
("myocardial infarction"). BM25 only matches exact words, so a casual query
misses papers that use the professional name. ``VocabExpander`` finds lay
phrases in a query and appends the professional name, keeping the original
words, so BM25 can match either form.

The mapping is kept deliberately conservative:

* only the concept's consumer-preferred name (and its plural) is used as a
  lay phrase, never the many misspellings and fragments in the CHV;
* a phrase that names more than one concept is skipped (ambiguous);
* phrases of three letters or fewer, and stopwords, are skipped;
* the professional name must itself be a CHV term with a familiarity score
  below ``MAX_FAMILIARITY`` (CHV scores run 0-1, higher = easier for lay
  readers). This drops everyday words ("persons", familiarity 1.0) and the
  unscored UMLS bookkeeping names ("more (qualifier value)");
* phrases are matched longest first, so "high blood pressure" wins over
  "blood pressure".
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from paperlens.text import STOPWORDS, tokenize

MAX_PHRASE_TOKENS = 5
MAX_FAMILIARITY = 0.7
# UMLS names often carry qualifiers that never appear in papers.
_QUALIFIERS = re.compile(
    r"\s*\((?:disorder|finding|body structure|substance|procedure)\)|,?\s+nos\b"
)

# Column positions in CHV_concepts_terms_flatfile_20110204.tsv. The file puts
# the professional (UMLS) name before the consumer (CHV) name.
_CUI, _TERM, _PROFESSIONAL, _CONSUMER = 0, 1, 2, 3
_DISPARAGED = 7
_COMBO_SCORE = 11


def _clean_professional(name: str) -> str:
    return _QUALIFIERS.sub("", name).strip()


def _familiarity(value: str) -> float | None:
    try:
        score = float(value)
    except ValueError:
        return None
    return score if score >= 0 else None


def build_mapping(rows: Iterable[list[str]]) -> dict[tuple[str, ...], str]:
    """Map lay phrases (as token tuples) to a professional name.

    ``rows`` are CHV concept-term rows. Returns only unambiguous phrases whose
    professional name is unfamiliar to lay readers and adds at least one word
    the phrase does not already have.
    """

    rows = [row for row in rows if len(row) > _COMBO_SCORE]
    familiarity = {
        (row[_CUI], row[_TERM].strip().lower()): _familiarity(row[_COMBO_SCORE]) for row in rows
    }
    candidates: dict[tuple[str, ...], set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        if row[_DISPARAGED].strip().lower() == "yes":
            continue
        consumer = row[_CONSUMER].strip()
        professional = _clean_professional(row[_PROFESSIONAL])
        if not consumer or not professional:
            continue
        score = familiarity.get((row[_CUI], row[_PROFESSIONAL].strip().lower()))
        if score is None or score >= MAX_FAMILIARITY:
            continue
        professional_tokens = set(tokenize(professional))
        for phrase in (consumer, consumer + "s"):
            tokens = tuple(tokenize(phrase))
            if not tokens or len(tokens) > MAX_PHRASE_TOKENS:
                continue
            if len(tokens) == 1 and (len(tokens[0]) <= 3 or tokens[0] in STOPWORDS):
                continue
            if professional_tokens <= set(tokens):
                continue  # nothing new to add
            candidates[tokens].add((row[_CUI], professional))

    mapping = {}
    for tokens, targets in candidates.items():
        concepts = {cui for cui, _ in targets}
        if len(concepts) == 1:
            mapping[tokens] = sorted(name for _, name in targets)[0]
    return mapping


def load_chv(path: Path) -> dict[tuple[str, ...], str]:
    with path.open(encoding="utf-8", errors="replace", newline="") as handle:
        return build_mapping(csv.reader(handle, delimiter="\t"))


class VocabExpander:
    def __init__(self, mapping: dict[tuple[str, ...], str]):
        self.mapping = mapping

    @classmethod
    def from_file(cls, path: Path) -> VocabExpander:
        return cls(load_chv(path))

    def expand(self, query: str) -> tuple[str, list[str]]:
        """Return the query with professional words appended, and the words added per phrase.

        Only words not already in the query are added; short words and stopwords
        from the professional name are dropped.
        """

        tokens = tokenize(query)
        present = set(tokens)
        additions: list[str] = []
        index = 0
        while index < len(tokens):
            for length in range(min(MAX_PHRASE_TOKENS, len(tokens) - index), 0, -1):
                name = self.mapping.get(tuple(tokens[index : index + length]))
                if name is not None:
                    new_words = [
                        word
                        for word in tokenize(name)
                        if word not in present and word not in STOPWORDS and len(word) > 3
                    ]
                    if new_words:
                        additions.append(" ".join(new_words))
                        present.update(new_words)
                    index += length
                    break
            else:
                index += 1
        if not additions:
            return query, []
        return " ".join([query, *additions]), additions
