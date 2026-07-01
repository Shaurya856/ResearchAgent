from __future__ import annotations

import asyncio
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.types import Command, Send
from pydantic import BaseModel, Field

from app.scoring.credibility import score_result
from app.search.provider import SearchResult
from app.search.tavily import TavilySearchProvider
from app.state import ClaimRegistry, Finding

_MAX_LOOP_ITERATIONS = 3
_MAX_SUB_TOPICS = 3
_MIN_CREDIBILITY = 0.5  # keep looping until we hit this or run out of iterations

_AUTHORITATIVE_SUFFIXES = {
    "technical": "site:arxiv.org OR site:ieee.org OR site:acm.org research paper",
    "news": "site:reuters.com OR site:apnews.com OR site:bbc.com",
    "general": "site:wikipedia.org OR site:britannica.com",
}


class ExtractedClaims(BaseModel):
    claims: list[str] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    best_source_url: str = ""
    best_source_title: str = ""


class GapAnalysis(BaseModel):
    uncovered_steps: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    topic_too_broad: bool = False
    sub_topics: list[str] = Field(default_factory=list)
    all_steps_satisfied: bool = False


_EXTRACT_SYSTEM = """You are a research analyst. Given search results and a research topic, use the provided tool to extract:
- claims: factual statements found in the results (up to 5)
- key_facts: notable supporting details (up to 3)
- best_source_url: URL of the most authoritative source
- best_source_title: title of that source"""

_GAP_SYSTEM = """You are a research QA analyst. Use the provided tool to analyze coverage:
- uncovered_steps: which active_steps are not yet addressed by the findings
- contradictions: claims that contradict each other (describe the conflict briefly)
- topic_too_broad: true only if the topic must be split to make progress
- sub_topics: if topic_too_broad, 2-3 more specific angles
- all_steps_satisfied: true if every active_step is addressed"""

_extract_llm = None
_gap_llm = None


def _get_extract_llm():
    global _extract_llm
    if _extract_llm is None:
        _extract_llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=os.environ["GROQ_API_KEY"],
        ).with_structured_output(ExtractedClaims)
    return _extract_llm


def _get_gap_llm():
    global _gap_llm
    if _gap_llm is None:
        _gap_llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=os.environ["GROQ_API_KEY"],
        ).with_structured_output(GapAnalysis)
    return _gap_llm


def _results_to_text(results: list[SearchResult]) -> str:
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r.title}\nURL: {r.url}\n{r.content[:600]}")
    return "\n\n".join(lines)


async def researcher_node(state: dict) -> Command:
    query: str = state["query"]
    query_type: str = state["query_type"]
    active_steps: list[str] = state["active_steps"]
    topic: str = state["topic"]
    current_depth: int = state["current_depth"]
    max_depth: int = state["max_depth"]
    remaining_spawns: int = state["remaining_spawns"]
    registry: ClaimRegistry = state["claim_registry"]

    # Claim registry: skip if topic already reserved or completed
    if topic in registry.completed:
        existing = registry.completed[topic]
        return Command(update={"findings": [existing], "spawn_count": 0, "claim_registry": registry})

    if topic in registry.reserved:
        return Command(update={"findings": [], "spawn_count": 0, "claim_registry": registry})

    # Reserve this topic
    registry = ClaimRegistry(
        reserved={**registry.reserved, topic: f"researcher-{topic[:20]}"},
        completed=dict(registry.completed),
    )

    provider = TavilySearchProvider()
    extract_llm = _get_extract_llm()
    gap_llm = _get_gap_llm()

    all_claims: list[str] = []
    all_sources: list[tuple[str, str]] = []  # (claim_text, url)
    best_source_url = ""
    best_source_title = ""
    best_score = 0.0
    contradictions: list[str] = []

    for iteration in range(_MAX_LOOP_ITERATIONS):
        if iteration == 0:
            search_query = f"{query} {topic}"
        elif best_score < _MIN_CREDIBILITY:
            # Previous results were low quality — target authoritative sources
            suffix = _AUTHORITATIVE_SUFFIXES.get(query_type, "")
            search_query = f"{query} {topic} {suffix}".strip()
        else:
            search_query = f"{query} {topic} {' '.join(active_steps[:2])}"
        results = await provider.search(search_query)

        # Score each result concurrently (fix: was sequential, each awaiting 2 network calls)
        combined_claim = " ".join(all_claims[:3]) if all_claims else topic
        scores = await asyncio.gather(
            *[score_result(r, combined_claim, query_type, all_sources) for r in results]
        )
        scored: list[tuple[float, SearchResult]] = sorted(
            zip(scores, results), key=lambda x: x[0], reverse=True
        )
        top_results = [r for _, r in scored[:3]]

        if top_results:
            # Extract claims (LLM call 1)
            results_text = _results_to_text(top_results)
            try:
                extraction: ExtractedClaims = await extract_llm.ainvoke([
                    SystemMessage(content=_EXTRACT_SYSTEM),
                    HumanMessage(content=(
                        f"Topic: {topic}\nActive steps: {active_steps}\n\n"
                        f"Search results:\n{results_text}"
                    )),
                ])
            except Exception:
                extraction = ExtractedClaims(
                    claims=[top_results[0].content[:300]],
                    best_source_url=top_results[0].url,
                    best_source_title=top_results[0].title,
                )
            all_claims.extend(extraction.claims)
            for claim in extraction.claims:
                all_sources.append((claim, extraction.best_source_url or (top_results[0].url if top_results else "")))

            top_score = scored[0][0] if scored else 0.0
            if top_score > best_score:
                best_score = top_score
                best_source_url = extraction.best_source_url or (top_results[0].url if top_results else "")
                best_source_title = extraction.best_source_title or (top_results[0].title if top_results else "")

        # Gap detection + contradiction check (LLM call 2)
        try:
            gap: GapAnalysis = await gap_llm.ainvoke([
                SystemMessage(content=_GAP_SYSTEM),
                HumanMessage(content=(
                    f"Topic: {topic}\n"
                    f"Active steps: {active_steps}\n"
                    f"Current findings: {all_claims}\n"
                    f"Iteration: {iteration + 1}/{_MAX_LOOP_ITERATIONS}"
                )),
            ])
        except Exception:
            gap = GapAnalysis(all_steps_satisfied=bool(all_claims), uncovered_steps=[])
        contradictions = gap.contradictions

        if gap.all_steps_satisfied and best_score >= _MIN_CREDIBILITY:
            break

        # Spawn sub-researchers if topic too broad and budget allows
        if (
            gap.topic_too_broad
            and current_depth < max_depth
            and remaining_spawns > 0
            and gap.sub_topics
        ):
            sub_topics = gap.sub_topics[:min(_MAX_SUB_TOPICS, remaining_spawns)]
            # Divide remaining budget among children after accounting for this spawn
            budget_each = max(0, (remaining_spawns - len(sub_topics)) // len(sub_topics))

            # Build partial finding for this node
            partial_claim = "; ".join(all_claims[:3]) if all_claims else f"Research on {topic} — split into sub-topics"
            finding = Finding(
                claim=partial_claim,
                source=best_source_url,
                credibility_score=best_score,
                contradicts=contradictions,
                incomplete=True,
                incomplete_reason="max_depth_reached" if current_depth + 1 >= max_depth else "",
            )

            # Mark as completed in registry
            new_registry = ClaimRegistry(
                reserved={k: v for k, v in registry.reserved.items() if k != topic},
                completed={**registry.completed, topic: finding},
            )

            sends = [
                Send(
                    "researcher",
                    {
                        **state,
                        "topic": sub_topic,
                        "current_depth": current_depth + 1,
                        "remaining_spawns": budget_each,
                        "claim_registry": new_registry,
                    },
                )
                for sub_topic in sub_topics
            ]
            return Command(
                update={
                    "findings": [finding],
                    "spawn_count": len(sub_topics),
                    "claim_registry": new_registry,
                },
                goto=sends,
            )

        if (gap.all_steps_satisfied and best_score >= _MIN_CREDIBILITY) or iteration == _MAX_LOOP_ITERATIONS - 1:
            break

    # Build final finding
    claim_text = "; ".join(all_claims[:5]) if all_claims else f"No findings retrieved for: {topic}"
    incomplete = not all_claims
    incomplete_reason = "max_total_spawns_reached" if remaining_spawns <= 0 and not all_claims else ""

    finding = Finding(
        claim=claim_text,
        source=best_source_url,
        credibility_score=best_score,
        contradicts=contradictions,
        incomplete=incomplete,
        incomplete_reason=incomplete_reason,
    )

    new_registry = ClaimRegistry(
        reserved={k: v for k, v in registry.reserved.items() if k != topic},
        completed={**registry.completed, topic: finding},
    )

    return Command(
        update={
            "findings": [finding],
            "spawn_count": 0,
            "claim_registry": new_registry,
        }
    )
