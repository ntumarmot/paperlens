from __future__ import annotations

from paperlens.models import Document
from paperlens.openalex import OpenAlexClient


class FakeResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {
            "results": [
                {
                    "id": "https://openalex.org/W1",
                    "display_name": "Aspirin and platelet aggregation",
                    "publication_year": 2020,
                    "cited_by_count": 12,
                    "doi": "https://doi.org/10.0/example",
                    "primary_location": {"landing_page_url": "https://example.test/paper"},
                    "authorships": [{"author": {"display_name": "A. Researcher"}}],
                    "referenced_works": ["https://openalex.org/W0"],
                }
            ]
        }


class FakeSession:
    def get(self, *args, **kwargs):
        return FakeResponse()


def test_title_match_is_written_to_cache(tmp_path):
    cache_path = tmp_path / "openalex.json"
    client = OpenAlexClient(cache_path, session=FakeSession())
    document = Document("d1", "Aspirin and platelet aggregation", "abstract")
    match = client.fetch(document)
    assert match.openalex_id.endswith("W1")
    assert match.match_score == 1
    assert client.get_cached(document)["cited_by_count"] == 12
    assert cache_path.exists()
