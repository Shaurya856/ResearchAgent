from __future__ import annotations

import json
import os
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.state import AggregatedFindings, FinalReport, ReportSection, ResearchState

_SYSTEM_MD = """You are a senior research writer. Write a comprehensive, well-structured research report in Markdown.

Rules:
- Every claim must cite its source inline: (Source: <url>)
- Structure: one ## section per active research step
- Claims that are incomplete must be flagged with *[incomplete: <reason>]*
- End with a "## Further Research Required" section listing unresolved contradictions and uncovered steps
- Do NOT hallucinate facts not present in the findings
- Be concise but thorough"""

_SYSTEM_JSON = """You are a senior research writer. Write a research report as a JSON object.

Schema:
{
  "title": "string",
  "sections": [
    {
      "step": "active step name",
      "findings": [{"claim": "...", "source": "url", "incomplete": bool, "incomplete_reason": "..."}]
    }
  ],
  "further_research": {
    "unresolved_contradictions": ["..."],
    "uncovered_steps": ["..."]
  }
}

Output ONLY the JSON object. No markdown fences. Every claim must be sourced from the provided findings."""

_SYSTEM_HTML = """You are a senior research writer. Write a research report as a complete HTML document.

Rules:
- Use semantic HTML: <article>, <section>, <h1>, <h2>, <p>, <ul>, <li>, <cite>
- Every claim must include a <cite><a href="url">source</a></cite>
- Incomplete findings get a <span class="incomplete"> wrapper
- End with a <section id="further-research"> for contradictions and coverage gaps
- Do NOT hallucinate facts not present in the findings"""

_SYSTEMS = {
    "markdown": _SYSTEM_MD,
    "json": _SYSTEM_JSON,
    "html": _SYSTEM_HTML,
}

_URL_RE = re.compile(r'https?://[^\s\)\]>]+')
_SOURCE_INLINE_RE = re.compile(r'\s*\(Source:[^)]*\)', re.IGNORECASE)

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=os.environ["GROQ_API_KEY"],
            streaming=True,
        )
    return _llm


def _parse_json(text: str, query: str) -> FinalReport:
    """Parse the writer's JSON output into FinalReport."""
    try:
        data = json.loads(text.strip())
        sections = [
            ReportSection(
                step=s.get("step", ""),
                claims=[f["claim"] for f in s.get("findings", [])],
                sources=[f["source"] for f in s.get("findings", []) if f.get("source")],
            )
            for s in data.get("sections", [])
        ]
        fr_data = data.get("further_research", {})
        further = (
            fr_data if isinstance(fr_data, list)
            else fr_data.get("unresolved_contradictions", []) + fr_data.get("uncovered_steps", [])
        )
        return FinalReport(title=data.get("title", query), sections=sections, further_research=further)
    except Exception:
        return FinalReport(title=query)


def _parse_markdown(text: str, query: str) -> FinalReport:
    """Deterministically parse the writer's markdown into FinalReport."""
    sections: list[ReportSection] = []
    further_research: list[str] = []
    title = query

    # Extract # title if present
    title_match = re.search(r'^#\s+(.+)$', text, re.MULTILINE)
    if title_match:
        title = title_match.group(1).strip()

    # Split into ## blocks
    blocks = re.split(r'^##\s+', text, flags=re.MULTILINE)
    for block in blocks[1:]:  # skip preamble before first ##
        lines = block.strip().splitlines()
        if not lines:
            continue
        heading = lines[0].strip()
        body = '\n'.join(lines[1:]).strip()

        urls = _URL_RE.findall(body)
        # Strip inline (Source: ...) annotations to get clean claims
        clean_body = _SOURCE_INLINE_RE.sub('', body)

        if 'further research' in heading.lower():
            further_research = [
                li.lstrip('-*• ').strip()
                for li in clean_body.splitlines()
                if li.strip().lstrip('-*• ')
            ]
        else:
            # Each sentence or bullet is a claim
            claims = [
                li.lstrip('-*• ').strip()
                for li in clean_body.splitlines()
                if li.strip().lstrip('-*• ')
            ]
            sections.append(ReportSection(
                step=heading,
                claims=claims,
                sources=list(dict.fromkeys(urls)),  # deduplicate, preserve order
            ))

    return FinalReport(title=title, sections=sections, further_research=further_research)


def _build_user_prompt(state: ResearchState) -> str:
    agg: AggregatedFindings = state["aggregated"]
    lines = [
        f"Query: {state['query']}",
        f"Query type: {state['query_type']}",
        f"Active steps: {state['active_steps']}",
        "",
        "=== Findings ===",
    ]
    for i, f in enumerate(agg.findings, 1):
        lines.append(
            f"[{i}] Claim: {f.claim}\n"
            f"    Source: {f.source}\n"
            f"    Credibility: {f.credibility_score:.2f}\n"
            f"    Incomplete: {f.incomplete} ({f.incomplete_reason})\n"
            f"    Contradicts: {f.contradicts}"
        )
    if agg.unresolved_contradictions:
        lines += ["", "=== Unresolved Contradictions ==="]
        lines += [f"- {c}" for c in agg.unresolved_contradictions]
    if agg.uncovered_steps:
        lines += ["", "=== Uncovered Steps ==="]
        lines += [f"- {s}" for s in agg.uncovered_steps]
    return "\n".join(lines)


async def writer_node(state: ResearchState) -> dict:
    fmt = state.get("output_format", "markdown")
    system = _SYSTEMS.get(fmt, _SYSTEM_MD)
    llm = _get_llm()

    messages = [
        SystemMessage(content=system),
        HumanMessage(content=_build_user_prompt(state)),
    ]

    # Invoke with streaming — LangGraph captures tokens via stream_mode="messages"
    response = await llm.ainvoke(messages)

    # Parse streamed output into FinalReport — strategy depends on format
    if fmt == "json":
        final_report = _parse_json(response.content, state["query"])
    elif fmt == "markdown":
        final_report = _parse_markdown(response.content, state["query"])
    else:
        # HTML: raw content preserved; structured fields not extractable
        final_report = FinalReport(title=state["query"])

    return {"report": response.content, "final_report": final_report}
