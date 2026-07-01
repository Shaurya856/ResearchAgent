from __future__ import annotations

import operator
from typing import Annotated, Literal
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class Finding(BaseModel):
    claim: str
    source: str
    credibility_score: float
    contradicts: list[str] = Field(default_factory=list)
    incomplete: bool = False
    incomplete_reason: str = ""  # "max_depth_reached" | "max_total_spawns_reached" | ""


class ClaimRegistry(BaseModel):
    reserved: dict[str, str] = Field(default_factory=dict)
    completed: dict[str, Finding] = Field(default_factory=dict)


def _merge_registries(a: ClaimRegistry, b: ClaimRegistry) -> ClaimRegistry:
    merged_completed = {**a.completed, **b.completed}
    merged_reserved = {**a.reserved, **b.reserved}
    for topic in merged_completed:
        merged_reserved.pop(topic, None)
    return ClaimRegistry(reserved=merged_reserved, completed=merged_completed)


class ResearchPlan(BaseModel):
    query_type: Literal["technical", "news", "general"]
    active_steps: list[str]


class AggregatedFindings(BaseModel):
    findings: list[Finding] = Field(default_factory=list)
    unresolved_contradictions: list[str] = Field(default_factory=list)
    uncovered_steps: list[str] = Field(default_factory=list)


class ReportSection(BaseModel):
    step: str
    claims: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    title: str
    sections: list[ReportSection] = Field(default_factory=list)
    further_research: list[str] = Field(default_factory=list)


class ResearchState(TypedDict):
    # Input
    query: str
    output_format: Literal["markdown", "json", "html"]
    depth: int
    max_concurrent: int
    max_total_spawns: int

    # Planner
    query_type: str
    active_steps: list[str]

    # Accumulated from researcher nodes (reducers)
    findings: Annotated[list[Finding], operator.add]
    claim_registry: Annotated[ClaimRegistry, _merge_registries]
    spawn_count: Annotated[int, operator.add]

    # Aggregator
    aggregated: AggregatedFindings

    # Writer
    report: str          # raw streamed text
    final_report: FinalReport  # parsed structured output


class ResearcherInput(TypedDict):
    """State passed to each researcher via Send."""
    query: str
    query_type: str
    active_steps: list[str]
    topic: str
    current_depth: int
    max_depth: int
    remaining_spawns: int
    claim_registry: ClaimRegistry
