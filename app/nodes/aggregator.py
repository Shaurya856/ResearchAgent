from __future__ import annotations

import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from app.state import AggregatedFindings, Finding, ResearchState

_INCOMPLETE_PENALTIES = {
    "max_depth_reached": 0.8,
    "max_total_spawns_reached": 0.7,
    "": 1.0,
}

_CONTRADICTION_THRESHOLD = 0.15

_RESOLVE_SYSTEM = """You are a fact-checker. Two findings contradict each other and their credibility scores are too close to resolve by score alone.

Use the provided tool to report:
- winner_index: 0 (keep finding A), 1 (keep finding B), or -1 (cannot resolve)
- explanation: one sentence reason

Evaluate based on source authority, claim specificity, and internal consistency."""


class ContradictionResolution(BaseModel):
    winner_index: int
    explanation: str = ""


_resolve_llm = None


def _get_resolve_llm():
    global _resolve_llm
    if _resolve_llm is None:
        _resolve_llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=os.environ["GROQ_API_KEY"],
        ).with_structured_output(ContradictionResolution)
    return _resolve_llm


def _apply_incomplete_penalty(finding: Finding) -> Finding:
    penalty = _INCOMPLETE_PENALTIES.get(finding.incomplete_reason, 1.0)
    return finding.model_copy(update={"credibility_score": finding.credibility_score * penalty})


async def aggregator_node(state: ResearchState) -> dict:
    raw_findings: list[Finding] = state.get("findings", [])
    active_steps: list[str] = state.get("active_steps", [])

    # 1. Apply incomplete penalties
    penalized = [_apply_incomplete_penalty(f) for f in raw_findings]

    # 2. Resolve contradictions
    deduplicated: list[Finding] = []
    unresolved: list[str] = []
    resolve_llm = _get_resolve_llm()

    for finding in penalized:
        conflict_found = False
        for i, existing in enumerate(deduplicated):
            if not (finding.contradicts or existing.contradicts):
                continue
            # Check if they reference each other
            mentions = (
                existing.claim[:50] in " ".join(finding.contradicts)
                or finding.claim[:50] in " ".join(existing.contradicts)
            )
            if not mentions:
                continue
            conflict_found = True
            score_diff = abs(finding.credibility_score - existing.credibility_score)
            if score_diff >= _CONTRADICTION_THRESHOLD:
                # Resolve by score
                if finding.credibility_score > existing.credibility_score:
                    deduplicated[i] = finding
            else:
                # LLM call to resolve
                try:
                    resolution: ContradictionResolution = await resolve_llm.ainvoke([
                        SystemMessage(content=_RESOLVE_SYSTEM),
                        HumanMessage(content=(
                            f"Finding A (score {existing.credibility_score:.2f}): {existing.claim}\n"
                            f"Source A: {existing.source}\n\n"
                            f"Finding B (score {finding.credibility_score:.2f}): {finding.claim}\n"
                            f"Source B: {finding.source}"
                        )),
                    ])
                    if resolution.winner_index == 1:
                        deduplicated[i] = finding
                    elif resolution.winner_index == -1:
                        unresolved.append(
                            f"{existing.claim[:80]!r} vs {finding.claim[:80]!r}"
                        )
                except Exception:
                    unresolved.append(
                        f"{existing.claim[:80]!r} vs {finding.claim[:80]!r}"
                    )
            break

        if not conflict_found:
            deduplicated.append(finding)

    # 3. Coverage check — match findings against active_steps
    uncovered: list[str] = []
    for step in active_steps:
        step_lower = step.lower()
        covered = any(step_lower in f.claim.lower() or step_lower in (f.source or "").lower() for f in deduplicated)
        if not covered:
            uncovered.append(step)

    return {
        "aggregated": AggregatedFindings(
            findings=deduplicated,
            unresolved_contradictions=unresolved,
            uncovered_steps=uncovered,
        )
    }
