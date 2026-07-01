# Multi-LLM Deep Research Framework

An autonomous deep research agent built on LangGraph that takes a query and returns a fully cited, structured research report — streamed live over SSE.

Small models (Llama 3.1 8B via Groq) handle all intermediate steps. The large model (Llama 3.3 70B via Groq) is used exactly once, at the writer stage.

---

## Architecture

```
User Query
    │
    ▼
┌─────────┐   structured output   ┌──────────────┐
│ Planner │  ──────────────────▶  │ ResearchPlan │
│ 8B · 1x │                       │ query_type   │
└─────────┘                       │ active_steps │
    │                             └──────────────┘
    │ Send API (fan-out)
    ▼
┌────────────────────────────────────────────────┐
│  Researcher × N  (parallel, depth-limited)     │
│  8B · 2x per loop                              │
│  search → score → extract claims → gap check  │
│  └─ spawns child researchers if too broad      │
└────────────────────────────────────────────────┘
    │ (fan-in)
    ▼
┌────────────┐   structured output   ┌─────────────────────┐
│ Aggregator │  ──────────────────▶  │ AggregatedFindings  │
│  8B · 0–1x │                       │ findings            │
└────────────┘                       │ contradictions      │
    │                                │ uncovered_steps     │
    ▼                                └─────────────────────┘
┌────────┐   stream tokens + parse   ┌─────────────┐
│ Writer │  ──────────────────────▶  │ FinalReport │
│ 70B·1x │                           │ title       │
└────────┘                           │ sections[]  │
                                     │ further_research │
                                     └─────────────┘
```

---

## Streaming

The FastAPI endpoint `POST /research` returns a single SSE stream with two event types running simultaneously:

| Event | When | Use for |
|---|---|---|
| `updates` | Each node completes | Progress UI (planner → researchers → aggregator → writer) |
| `messages` | Each writer token | Typewriter render of the final report |

```bash
curl -N -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "How does RAG work?", "depth": "standard"}'
```

SSE output:
```
event: updates
data: {"planner": {"query_type": "technical", "active_steps": [...]}}

event: updates
data: {"researcher": {"findings": [...]}}

event: messages
data: {"token": "Retrieval", "node": "writer"}

event: messages
data: {"token": "-Augmented", "node": "writer"}

event: updates
data: {"writer": {"report": "...", "final_report": {"title": ..., "sections": [...]}}}
```

---

## Structured Output

| Node | Method | Streaming |
|---|---|---|
| Planner | `with_structured_output(ResearchPlan)` | No |
| Aggregator | `with_structured_output(ContradictionResolution)` | No |
| Writer | Token stream → regex parse into `FinalReport` | Yes |

---

## Credibility Scoring

Each search result is scored before claims are extracted:

```
technical: 0.2×recency + 0.3×source_type + 0.5×citation_count
news:      0.6×recency + 0.3×source_type + 0.1×citation_count
general:   0.3×recency + 0.4×source_type + 0.3×citation_count

+ 0.1 recency boost   (published within 2 years)
+ 0.1 corroboration   (same claim in independent source via Voyage AI embeddings)
```

Source type scores: arxiv/ieee/nature → 0.9 · reuters/bbc/ap → 0.7 · wikipedia → 0.6 · blogs → 0.3

If the best credibility score after a search iteration is below 0.5, the researcher retries with a query targeting authoritative sources (e.g. `site:arxiv.org OR site:ieee.org`).

---

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Fill in your API keys
```

**Required API keys** (all have free tiers):

| Key | Get it at |
|---|---|
| `GROQ_API_KEY` | console.groq.com |
| `TAVILY_API_KEY` | tavily.com |
| `VOYAGE_API_KEY` | dash.voyageai.com |

```bash
uvicorn app.main:app --reload
```

---

## API

### `POST /research`

```json
{
  "query": "string",
  "output_format": "markdown | json | html",
  "depth": "shallow | standard | deep",
  "max_concurrent": 5,
  "max_total_spawns": 20
}
```

`depth` controls how many levels of child researchers can be spawned:

| depth | max_depth |
|---|---|
| shallow | 1 |
| standard | 2 |
| deep | 3 |

Response: `text/event-stream` with `updates` and `messages` events.

### `GET /health`

```json
{"status": "ok"}
```

---

## Project Structure

```
app/
├── main.py          # FastAPI app + SSE event generator
├── graph.py         # LangGraph graph (planner → researcher → aggregator → writer)
├── state.py         # TypedDict state + all Pydantic schemas
├── nodes/
│   ├── planner.py   # Query classification + research plan
│   ├── researcher.py# Search loop, credibility scoring, recursive spawning
│   ├── aggregator.py# Contradiction resolution, coverage check
│   └── writer.py    # Report generation + FinalReport parsing
├── search/
│   ├── provider.py  # SearchProvider protocol
│   └── tavily.py    # Tavily implementation
└── scoring/
    └── credibility.py  # Source scoring (domain + citations + recency + embeddings)
```
