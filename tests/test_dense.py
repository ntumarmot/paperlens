from __future__ import annotations

import numpy as np

from paperlens.dense import DenseRetriever
from paperlens.models import Document


class FakeModel:
    vocabulary = ["aspirin", "platelet", "plant"]

    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vector = np.asarray([lowered.count(term) for term in self.vocabulary], dtype=np.float32)
            norm = np.linalg.norm(vector)
            vectors.append(vector / norm if norm else vector)
        return np.asarray(vectors)


def test_dense_index_is_cached_and_searchable(tmp_path):
    documents = [
        Document("d1", "Aspirin", "platelet aggregation"),
        Document("d2", "Plants", "plant growth"),
    ]
    retriever = DenseRetriever(documents, cache_dir=tmp_path, model_name="fake", model=FakeModel())
    first = retriever.build_index()
    assert retriever.cache_path.exists()

    second_retriever = DenseRetriever(
        documents, cache_dir=tmp_path, model_name="fake", model=FakeModel()
    )
    second = second_retriever.build_index()
    np.testing.assert_allclose(first, second)
    assert second_retriever.search("aspirin platelet", top_k=1)[0].document.doc_id == "d1"


class RecordingModel(FakeModel):
    def __init__(self):
        self.seen: list[str] = []

    def encode(self, texts, **kwargs):
        self.seen.extend(texts)
        return super().encode(texts, **kwargs)


def test_model_specific_prefixes_are_applied(tmp_path):
    documents = [Document("d1", "Aspirin", "platelet aggregation")]
    model = RecordingModel()
    retriever = DenseRetriever(
        documents, cache_dir=tmp_path, model_name="intfloat/e5-small-v2", model=model
    )
    retriever.search("aspirin", top_k=1)
    assert model.seen == ["passage: Aspirin. platelet aggregation", "query: aspirin"]

    plain = DenseRetriever(documents, cache_dir=tmp_path, model_name="fake", model=FakeModel())
    assert plain.fingerprint != retriever.fingerprint
