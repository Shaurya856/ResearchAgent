from __future__ import annotations

import os
from tavily import AsyncTavilyClient

from .provider import SearchResult


class TavilySearchProvider:
    def __init__(self) -> None:
        self._client = AsyncTavilyClient(api_key=os.environ["TAVILY_API_KEY"])

    async def search(self, query: str) -> list[SearchResult]:
        try:
            response = await self._client.search(
                query,
                max_results=5,
                include_raw_content=False,
            )
        except Exception:
            # Retry once
            try:
                response = await self._client.search(
                    query,
                    max_results=5,
                    include_raw_content=False,
                )
            except Exception:
                return []

        results = []
        for r in response.get("results", []):
            results.append(
                SearchResult(
                    title=r.get("title", ""),
                    url=r.get("url", ""),
                    content=r.get("content", ""),
                    published_date=r.get("published_date"),
                )
            )
        return results
