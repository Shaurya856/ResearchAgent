from __future__ import annotations

import asyncio
import math
import os
from datetime import datetime, timezone

import httpx
import voyageai

from app.search.provider import SearchResult

_SOURCE_TYPE_SCORES: dict[str, float] = {
    "arxiv.org": 0.9,
    "ieee.org": 0.9,
    "nature.com": 0.9,
    "science.org": 0.9,
    "reuters.com": 0.7,
    "bbc.com": 0.7,
    "bbc.co.uk": 0.7,
    "apnews.com": 0.7,
    "wikipedia.org": 0.6,
}

_BLOG_INDICATORS = ("medium.com", "substack.com", "wordpress.com", "blogspot.com", "dev.to")


def source_type_score(url: str) -> float:
    url_lower = url.lower()
    for domain, score in _SOURCE_TYPE_SCORES.items():
        if domain in url_lower:
            return score
    for indicator in _BLOG_INDICATORS:
        if indicator in url_lower:
            return 0.3
    return 0.5


def recency_score(published_date: str | None) -> tuple[float, float]:
    """Return (normalized_recency_0_to_1, recency_boost)."""
    if not published_date:
        return 0.5, 0.0
    try:
        for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d", "%Y/%m/%d", "%B %d, %Y"):
            try:
                dt = datetime.strptime(published_date.strip(), fmt)
                break
            except ValueError:
                continue
        else:
            return 0.5, 0.0

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        age_days = (now - dt).days
        # Linear decay: 0 days → 1.0, 3650 days (10y) → 0.0
        normalized = max(0.0, 1.0 - age_days / 3650)
        boost = 0.1 if age_days <= 730 else 0.0  # within last 2 years
        return normalized, boost
    except Exception:
        return 0.5, 0.0


async def citation_count_score(title: str) -> float:
    """Return 0–1 normalized citation count from Semantic Scholar."""
    if not title:
        return 0.0
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                params={"query": title, "fields": "citationCount", "limit": 1},
            )
            resp.raise_for_status()
            papers = resp.json().get("data", [])
            if papers:
                count = papers[0].get("citationCount") or 0
                return min(1.0, math.log1p(count) / math.log1p(10_000))
    except Exception:
        pass
    return 0.0


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


_voyage_client: voyageai.AsyncClient | None = None


def _get_voyage_client() -> voyageai.AsyncClient:
    global _voyage_client
    if _voyage_client is None:
        _voyage_client = voyageai.AsyncClient(api_key=os.environ["VOYAGE_API_KEY"])
    return _voyage_client


async def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    result = await _get_voyage_client().embed(texts, model="voyage-3", input_type="document")
    return result.embeddings


async def corroboration_boost(
    new_claim: str,
    new_source_url: str,
    existing_claims: list[tuple[str, str]],  # (claim_text, source_url)
) -> float:
    """Return +0.1 if same claim found in another independent source, 0 otherwise."""
    if not existing_claims:
        return 0.0
    try:
        all_texts = [new_claim] + [c for c, _ in existing_claims]
        embeddings = await embed_texts(all_texts)
        new_emb = embeddings[0]
        new_domain = _extract_domain(new_source_url)
        for i, (_, src_url) in enumerate(existing_claims):
            if _extract_domain(src_url) == new_domain:
                continue  # same source domain, not independent
            sim = cosine_similarity(new_emb, embeddings[i + 1])
            if sim > 0.85:
                return 0.1
    except Exception:
        pass
    return 0.0


def _extract_domain(url: str) -> str:
    try:
        from urllib.parse import urlparse
        return urlparse(url).netloc.lower().removeprefix("www.")
    except Exception:
        return url


async def score_result(
    result: SearchResult,
    claim_text: str,
    query_type: str,
    existing_claims: list[tuple[str, str]],
) -> float:
    src_score = source_type_score(result.url)
    recency, r_boost = recency_score(result.published_date)

    # Citation count (Semantic Scholar) — best-effort
    cite_score = await citation_count_score(result.title)

    # Corroboration via embeddings
    c_boost = await corroboration_boost(claim_text, result.url, existing_claims)

    if query_type == "news":
        base = 0.6 * recency + 0.3 * src_score + 0.1 * cite_score
    elif query_type == "technical":
        base = 0.2 * recency + 0.3 * src_score + 0.5 * cite_score
    else:
        base = 0.3 * recency + 0.4 * src_score + 0.3 * cite_score

    return min(1.0, base + r_boost + c_boost)
