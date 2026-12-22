from paperlens.text import best_matching_sentence
from paperlens.ui import NO_OVERLAP_NOTE, evidence_box


def test_best_sentence_prefers_query_overlap():
    abstract = "Plants grow in light. Aspirin reduces platelet aggregation in patients."
    assert best_matching_sentence(abstract, "aspirin platelet") == (
        "Aspirin reduces platelet aggregation in patients."
    )


def test_best_sentence_is_empty_without_overlap():
    abstract = "Plants grow. Photosynthesis needs light and water."
    assert best_matching_sentence(abstract, "aspirin platelet") == ""


def test_evidence_box_labels_source_and_handles_missing_sentence():
    html = evidence_box("Aspirin <b>works</b>.")
    assert "依查詢詞重疊選出" in html
    assert "&lt;b&gt;" in html
    assert NO_OVERLAP_NOTE in evidence_box("")
