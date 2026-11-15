from paperlens.models import Document, SearchHit
from paperlens.query_expansion import expand_query


def test_expansion_excludes_original_terms_and_stopwords():
    hits = [
        SearchHit(Document("d1", "Immune response", "vitamin signaling immune cells"), 1.0),
        SearchHit(Document("d2", "Immune pathways", "immune regulation signaling"), 0.9),
    ]
    expanded, additions = expand_query("vitamin response", hits, expansion_terms=2)
    assert "vitamin" not in additions
    assert "response" not in additions
    assert "immune" in additions
    assert expanded.startswith("vitamin response")
