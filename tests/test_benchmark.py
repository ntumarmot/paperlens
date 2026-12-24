from __future__ import annotations

import numpy as np

from paperlens import benchmark as bench
from paperlens.bm25 import BM25Retriever
from paperlens.hybrid import reciprocal_rank_fusion
from paperlens.models import Document, SearchHit

DOCUMENTS = [
    Document("d1", "Aspirin and platelets", "Aspirin reduces platelet aggregation."),
    Document("d2", "Plant growth", "Nitrogen improves plant growth in soil."),
    Document("d3", "Platelet counts", "Platelet counts after surgery and aspirin use."),
    Document("q1", "Self paper", "Aspirin platelet aspirin platelet."),
]


def test_sparse_bm25_matches_reference_scores_and_order():
    reference = BM25Retriever(DOCUMENTS)
    fast = bench.SparseBM25(DOCUMENTS)
    queries = {"a": "aspirin platelet", "b": "plant soil nitrogen", "c": "unknownterm"}
    run = fast.search(queries, depth=10, exclude_self=False)
    for qid, text in queries.items():
        np.testing.assert_allclose(fast.score_batch([text])[0], reference.score(text))
        assert [doc_id for doc_id, _ in run[qid]] == [
            hit.document.doc_id for hit in reference.search(text, top_k=10)
        ]
    assert run["c"] == []


def test_self_matches_are_removed_only_when_requested():
    fast = bench.SparseBM25(DOCUMENTS)
    kept = fast.search({"q1": "aspirin platelet"}, depth=10, exclude_self=False)
    dropped = fast.search({"q1": "aspirin platelet"}, depth=10, exclude_self=True)
    assert "q1" in [doc_id for doc_id, _ in kept["q1"]]
    assert "q1" not in [doc_id for doc_id, _ in dropped["q1"]]

    embeddings = np.eye(4, dtype=np.float32)
    doc_ids = [document.doc_id for document in DOCUMENTS]
    dense = bench.dense_search(["q1"], embeddings[[3]], doc_ids, embeddings, depth=2)
    assert [doc_id for doc_id, _ in dense["q1"]][0] != "q1"


def test_rrf_matches_interactive_fusion():
    lexical = [("d1", 3.0), ("d3", 2.0), ("d2", 1.0)]
    semantic = [("d3", 0.9), ("d2", 0.8)]
    fused = bench.rrf([{"q": lexical}, {"q": semantic}], k=1, weights=[1.0, 3.0], depth=10)["q"]

    def hits(ranking):
        lookup = {document.doc_id: document for document in DOCUMENTS}
        return [SearchHit(document=lookup[doc_id], score=score) for doc_id, score in ranking]

    reference = reciprocal_rank_fusion(
        [hits(lexical), hits(semantic)], top_k=10, k=1, weights=[1.0, 3.0]
    )
    assert [doc_id for doc_id, _ in fused] == [hit.document.doc_id for hit in reference]
    np.testing.assert_allclose([score for _, score in fused], [hit.score for hit in reference])


def test_missing_queries_count_as_zero_and_bootstrap_is_seeded():
    qrels = {"a": {"d1": 1}, "b": {"d2": 1}, "c": {"d3": 0}}
    table = bench.per_query_metrics({"a": [("d1", 1.0)]}, qrels)
    assert set(table) == {"a", "b"}  # "c" has no relevant document
    assert table["b"]["nDCG@10"] == 0.0
    assert bench.aggregate(table)["MRR@10"] == 0.5

    other = {"a": {"nDCG@10": 0.0}, "b": {"nDCG@10": 0.0}}
    first = bench.paired_bootstrap(table, other, "nDCG@10")
    assert first == bench.paired_bootstrap(table, other, "nDCG@10")
    assert first["diff"] == 0.5


class CountingModel:
    max_seq_length = 8

    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        return np.asarray([[len(text), 1.0] for text in texts], dtype=np.float32)


def test_corpus_embeddings_resume_and_keep_document_order(tmp_path):
    cache_dir = tmp_path / "cache"
    model = CountingModel()
    embeddings, info = bench.encode_corpus(
        model, "fake", DOCUMENTS, cache_dir, chunk_size=2, log=lambda _: None
    )
    expected = [len(document.searchable_text) for document in DOCUMENTS]
    assert embeddings[:, 0].tolist() == expected
    assert info["documents"] == len(DOCUMENTS)
    assert model.calls == 2

    again = CountingModel()
    cached, _ = bench.encode_corpus(again, "fake", DOCUMENTS, cache_dir, log=lambda _: None)
    np.testing.assert_array_equal(cached, embeddings)
    assert again.calls == 0


def test_trec_run_round_trip(tmp_path):
    run = {"q": [("d1", 1.5), ("d2", 0.25)]}
    path = tmp_path / "run.trec"
    bench.write_trec_run(run, path, "test")
    assert bench.read_trec_run(path) == run


def test_missing_title_adds_no_placeholder_text():
    untitled = Document("x", "", "Only an abstract.")
    assert untitled.searchable_text == "Only an abstract."
    assert untitled.display_title == "Untitled document"
    assert Document("y", "Title", "").searchable_text == "Title."
