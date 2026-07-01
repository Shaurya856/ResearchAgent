from __future__ import annotations

import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from app.state import ResearchPlan, ResearchState, ClaimRegistry

_BASE_STEPS = [
    "gather information",
    "confirm source of truth",
    "refer citations",
]

_EXTRA_STEPS = {
    "technical": ["understand architecture", "analyze methodology"],
    "news": ["timeline of events", "verify recency of sources"],
    "general": [],
}

_SYSTEM = """You are a research planning expert. Use the provided tool to produce a structured research plan.

Classify the query as one of: technical, news, general.
Then produce active_steps combining base steps with case-specific steps.

Base steps (always include, in this order):
- gather information
- confirm source of truth
- refer citations

Additional steps:
- technical → add: understand architecture, analyze methodology
- news      → add: timeline of events, verify recency of sources
- general   → no extra steps"""

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=os.environ["GROQ_API_KEY"],
        ).with_structured_output(ResearchPlan)
    return _llm


async def planner_node(state: ResearchState) -> dict:
    llm = _get_llm()
    messages = [
        SystemMessage(content=_SYSTEM),
        HumanMessage(content=f"Query: {state['query']}"),
    ]
    plan: ResearchPlan = await llm.ainvoke(messages)

    return {
        "query_type": plan.query_type,
        "active_steps": plan.active_steps,
        "claim_registry": ClaimRegistry(),
        "spawn_count": 0,
    }
