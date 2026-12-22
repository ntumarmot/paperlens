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


def test_relevance_message_levels():
    from paperlens.ui import relevance_message

    level, text = relevance_message(0.51, 0.60)
    assert level == "warning" and "0.51" in text and "0.60" in text
    assert relevance_message(0.75, 0.60)[0] == "caption"
    assert relevance_message(None, 0.60) is None
    assert relevance_message(0.75, None) is None
