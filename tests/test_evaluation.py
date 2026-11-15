from pathlib import Path

from paperlens.evaluation import evaluate_method
from paperlens.models import DatasetBundle, Document, Query
from paperlens.service import PaperLensService


def test_evaluation_labels_truncated_metrics(tmp_path):
    dataset = DatasetBundle(
        name="test",
        root=Path(tmp_path),
        documents=[
            Document("d1", "Aspirin", "platelet response"),
            Document("d2", "Plant", "photosynthesis"),
        ],
        queries=[Query("q1", "aspirin platelet")],
        qrels={"q1": {"d1": 1}},
    )
    service = PaperLensService(dataset, cache_dir=tmp_path)
    result = evaluate_method(service, "bm25", top_k=1)
    assert result.metrics["MAP@1"] == 1
    assert result.metrics["MRR@1"] == 1
    assert "MAP" not in result.metrics
