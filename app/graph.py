from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.nodes.aggregator import aggregator_node
from app.nodes.planner import planner_node
from app.nodes.researcher import researcher_node
from app.nodes.writer import writer_node
from app.state import ClaimRegistry, ResearchState


def _route_to_researchers(state: ResearchState) -> list[Send]:
    active_steps = state["active_steps"]
    max_depth = state["depth"]
    remaining = state["max_total_spawns"]
    budget_each = max(1, remaining // max(len(active_steps), 1))
    registry = state.get("claim_registry") or ClaimRegistry()

    return [
        Send(
            "researcher",
            {
                "query": state["query"],
                "query_type": state["query_type"],
                "active_steps": active_steps,
                "topic": step,
                "current_depth": 0,
                "max_depth": max_depth,
                "remaining_spawns": budget_each,
                "claim_registry": registry,
            },
        )
        for step in active_steps
    ]


def build_graph():
    builder = StateGraph(ResearchState)

    builder.add_node("planner", planner_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("aggregator", aggregator_node)
    builder.add_node("writer", writer_node)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", _route_to_researchers, ["researcher"])
    builder.add_edge("researcher", "aggregator")
    builder.add_edge("aggregator", "writer")
    builder.add_edge("writer", END)

    return builder.compile()


graph = build_graph()
