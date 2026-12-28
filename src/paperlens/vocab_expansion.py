"""Expand lay health wording with professional terms from health vocabularies.

Two sources are supported: the Consumer Health Vocabulary (CHV) and the
MedlinePlus health topics. CHV is described first; MedlinePlus at the end.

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

MedlinePlus (``build_medlineplus_mapping``) is a list of about 1,000 health
topics, each with a title ("Blood Thinners"), aliases ("Anticoagulants") and
MeSH headings. It has no familiarity scores, so instead every name of a topic
can trigger the others, and a name is only added if it occurs as a phrase in
the paper collection (names papers never use, such as "brain attack", cannot
help BM25). Names of three letters or fewer (abbreviations such as "MI") are
skipped, and a phrase shared by several topics is skipped as ambiguous.
"""

from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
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


Mapping = dict[tuple[str, ...], tuple[str, ...]]


def build_mapping(rows: Iterable[list[str]]) -> Mapping:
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
            mapping[tokens] = (sorted(name for _, name in targets)[0],)
    return mapping


def load_chv(path: Path) -> Mapping:
    with path.open(encoding="utf-8", errors="replace", newline="") as handle:
        return build_mapping(csv.reader(handle, delimiter="\t"))


_PARENTHETICAL = re.compile(r"\s*\([^)]*\)")


def _topic_names(topic: ET.Element) -> list[str]:
    names = [topic.get("title", "")]
    names += [element.text or "" for element in topic.findall("also-called")]
    names += [element.text or "" for element in topic.findall("mesh-heading/descriptor")]
    cleaned = []
    for name in names:
        # MeSH writes "Kidney Failure, Chronic"; keep the head phrase.
        name = _PARENTHETICAL.sub("", name).split(",")[0].strip()
        tokens = tokenize(name)
        if tokens and len(tokens) <= MAX_PHRASE_TOKENS and len("".join(tokens)) > 3:
            cleaned.append(" ".join(tokens))
    return sorted(set(cleaned))


def build_medlineplus_mapping(topics: Iterable[ET.Element], corpus_texts: Iterable[str]) -> Mapping:
    """Map each name of a MedlinePlus topic to the topic's other names used in papers."""

    corpus = " " + " ".join(" ".join(tokenize(text)) for text in corpus_texts) + " "
    groups = [_topic_names(topic) for topic in topics]
    owners: dict[str, set[int]] = defaultdict(set)
    for index, names in enumerate(groups):
        for name in names:
            owners[name].add(index)

    mapping: Mapping = {}
    for names in groups:
        in_papers = [name for name in names if f" {name} " in corpus]
        for name in names:
            if len(owners[name]) > 1 or name in STOPWORDS:
                continue
            targets = tuple(other for other in in_papers if other != name)
            if targets:
                mapping[tuple(name.split())] = targets
    return mapping


def load_medlineplus(path: Path, corpus_texts: Iterable[str]) -> Mapping:
    root = ET.parse(path).getroot()
    topics = [t for t in root.findall("health-topic") if t.get("language") == "English"]
    return build_medlineplus_mapping(topics, corpus_texts)


def merge_mappings(*mappings: Mapping) -> Mapping:
    merged: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for mapping in mappings:
        for phrase, names in mapping.items():
            merged[phrase] += [name for name in names if name not in merged[phrase]]
    return {phrase: tuple(names) for phrase, names in merged.items()}


class VocabExpander:
    def __init__(self, mapping: Mapping):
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
                names = self.mapping.get(tuple(tokens[index : index + length]))
                if names is not None:
                    for name in names:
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
