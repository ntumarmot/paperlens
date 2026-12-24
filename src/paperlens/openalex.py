"""Small OpenAlex client with explicit local cache and conservative matching."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import requests

from paperlens.models import Document
from paperlens.text import normalize_title

API_ROOT = "https://api.openalex.org"


class OpenAlexError(RuntimeError):
    pass


@dataclass(slots=True)
class OpenAlexMatch:
    openalex_id: str
    display_name: str
    publication_year: int | None
    cited_by_count: int
    doi: str | None
    primary_location: str | None
    authors: list[str]
    referenced_works: list[str]
    match_score: float
    fetched_at: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "openalex_id": self.openalex_id,
            "display_name": self.display_name,
            "publication_year": self.publication_year,
            "cited_by_count": self.cited_by_count,
            "doi": self.doi,
            "primary_location": self.primary_location,
            "authors": self.authors,
            "referenced_works": self.referenced_works,
            "match_score": self.match_score,
            "fetched_at": self.fetched_at,
        }


class OpenAlexClient:
    def __init__(
        self,
        cache_path: str | Path,
        *,
        api_key: str | None = None,
        mailto: str | None = None,
        timeout: float = 12.0,
        session: requests.Session | None = None,
    ):
        self.cache_path = Path(cache_path)
        self.api_key = api_key or os.getenv("OPENALEX_API_KEY")
        self.mailto = mailto or os.getenv("OPENALEX_MAILTO")
        self.timeout = timeout
        self.session = session or requests.Session()
        self._cache = self._read_cache()

    def _read_cache(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.exists():
            return {}
        try:
            value = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise OpenAlexError(f"OpenAlex cache 無法讀取：{self.cache_path}") from exc
        if not isinstance(value, dict):
            raise OpenAlexError("OpenAlex cache 根節點必須是 JSON object")
        return value

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self._cache, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(self.cache_path)

    def get_cached(self, document: Document) -> dict[str, Any] | None:
        return self._cache.get(document.doc_id)

    def _request(self, path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
        request_params = dict(params or {})
        if self.api_key:
            request_params["api_key"] = self.api_key
        if self.mailto:
            request_params["mailto"] = self.mailto
        try:
            response = self.session.get(
                f"{API_ROOT}{path}", params=request_params, timeout=self.timeout
            )
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise OpenAlexError(f"OpenAlex request 失敗：{exc}") from exc
        if not isinstance(data, dict):
            raise OpenAlexError("OpenAlex 回傳格式不是 JSON object")
        return data

    @staticmethod
    def _parse_work(work: dict[str, Any], *, match_score: float) -> OpenAlexMatch:
        authorships = work.get("authorships") if isinstance(work.get("authorships"), list) else []
        authors = [
            str(item.get("author", {}).get("display_name"))
            for item in authorships
            if isinstance(item, dict) and item.get("author", {}).get("display_name")
        ]
        primary = work.get("primary_location")
        landing_page = primary.get("landing_page_url") if isinstance(primary, dict) else None
        return OpenAlexMatch(
            openalex_id=str(work.get("id", "")),
            display_name=str(work.get("display_name", "")),
            publication_year=work.get("publication_year")
            if isinstance(work.get("publication_year"), int)
            else None,
            cited_by_count=int(work.get("cited_by_count", 0) or 0),
            doi=str(work["doi"]) if work.get("doi") else None,
            primary_location=str(landing_page) if landing_page else None,
            authors=authors,
            referenced_works=[str(item) for item in work.get("referenced_works", [])],
            match_score=match_score,
            fetched_at=datetime.now(UTC).isoformat(),
        )

    def fetch(self, document: Document, *, minimum_title_score: float = 0.88) -> OpenAlexMatch:
        doi = str(document.metadata.get("doi", "")).strip()
        if doi:
            doi_value = doi.removeprefix("https://doi.org/").removeprefix("http://doi.org/")
            work = self._request(f"/works/https://doi.org/{doi_value}")
            match = self._parse_work(work, match_score=1.0)
        elif not document.title:
            raise OpenAlexError("這篇文件沒有標題，無法用標題查詢 OpenAlex")
        else:
            payload = self._request("/works", params={"search": document.title, "per-page": 5})
            results = payload.get("results") if isinstance(payload.get("results"), list) else []
            if not results:
                raise OpenAlexError("OpenAlex 找不到相近標題")
            normalized_target = normalize_title(document.title)
            candidates = [
                (
                    SequenceMatcher(
                        None, normalized_target, normalize_title(str(work.get("display_name", "")))
                    ).ratio(),
                    work,
                )
                for work in results
                if isinstance(work, dict)
            ]
            score, work = max(candidates, key=lambda candidate: candidate[0])
            if score < minimum_title_score:
                raise OpenAlexError(
                    f"最佳標題相似度只有 {score:.2f}，未寫入 cache，以免錯配。"
                )
            match = self._parse_work(work, match_score=score)

        self._cache[document.doc_id] = match.as_dict()
        self._save_cache()
        return match
