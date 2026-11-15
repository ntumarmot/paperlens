"""PaperLens: explainable hybrid retrieval for scientific papers."""

from paperlens.models import Document, Query, SearchHit, SearchResponse
from paperlens.service import PaperLensService

__all__ = ["Document", "PaperLensService", "Query", "SearchHit", "SearchResponse"]
__version__ = "0.1.0"
