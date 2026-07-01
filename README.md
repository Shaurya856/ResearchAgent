# Multi-LLM Deep Research Framework

An autonomous deep research agent built on LangGraph. Give it a query — it spawns parallel researcher nodes that search, score sources, extract claims, and detect gaps, then aggregates everything into a fully cited, structured report streamed live over SSE.

**Cost design:** small models (Llama 3.1 8B via Groq) run every repetitive step. The large model (Llama 3.3 70B via Groq) fires exactly once — at the writer.

---

## Architecture

![Architecture](/.artifacts/researcher-agent.svg)

```
User Query
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Planner  ·  Llama 3.1 8B  ·  1 LLM call            │
│  Classify query type · ground base steps             │
│  add case-specific steps → ResearchPlan              │
└──────────────────────────────────────────────────────┘
    │
    │  LangGraph Send API — fan-out, one node per step
    ▼
┌──────────────────────────────────────────────────────┐
│  Researcher × N  ·  Llama 3.1 8B  ·  2 LLM calls/loop│
│                                                      │
│  loop (up to 3 iterations):                         │
│    1. Retrieve    — Tavily search, no LLM            │
│    2. Score       — credibility formula, no LLM      │
│    3. Extract     — claims + citations, LLM call 1   │
│    4. Gap check   — vs active_steps, LLM call 2      │
│                                                      │
│  exit conditions:                                    │
│    • all steps satisfied AND score ≥ 0.5 → done     │
│    • topic too broad → spawn child researchers       │
│    • max iterations reached → emit partial finding   │
└──────────────────────────────────────────────────────┘
    │  fan-in (all researchers + child researchers)
    ▼
┌──────────────────────────────────────────────────────┐
│  Aggregator  ·  Llama 3.1 8B  ·  0–1 LLM calls      │
│  Weight incomplete findings · resolve contradictions │
│  coverage check vs active_steps                      │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Writer  ·  Llama 3.3 70B  ·  1 LLM call            │
│  Stream tokens → FinalReport (regex parse)           │
└──────────────────────────────────────────────────────┘
```

---

## Nodes

### Planner

**Model:** Llama 3.1 8B · **LLM calls:** 1 · **Output:** `ResearchPlan` via `with_structured_output()`

Classifies the query, then builds `active_steps` by combining fixed base steps with case-specific additions:

| Query type | Base steps (always) | Extra steps |
|---|---|---|
| `technical` | gather information, confirm source of truth, refer citations | understand architecture, analyze methodology |
| `news` | gather information, confirm source of truth, refer citations | timeline of events, verify recency of sources |
| `general` | gather information, confirm source of truth, refer citations | — |

```python
class ResearchPlan(BaseModel):
    query_type: Literal["technical", "news", "general"]
    active_steps: list[str]
```

---

### Researcher

**Model:** Llama 3.1 8B · **LLM calls:** 2 per loop iteration · **Spawning:** recursive via LangGraph `Send`

Each researcher receives a topic (one of the `active_steps`) and runs an internal loop:

#### Internal Loop

**Step 1 — Retrieve** (no LLM)
Tavily search. On first iteration: `"{query} {topic}"`. If the previous iteration returned low credibility (score < 0.5), retries with authoritative-source suffixes:
```
technical → site:arxiv.org OR site:ieee.org OR site:acm.org research paper
news      → site:reuters.com OR site:apnews.com OR site:bbc.com
general   → site:wikipedia.org OR site:britannica.com
```

**Step 2 — Score credibility** (no LLM)

Each result is scored using a query-type-aware weighted formula:

```
technical: 0.2×recency + 0.3×source_type + 0.5×citation_count
news:      0.6×recency + 0.3×source_type + 0.1×citation_count
general:   0.3×recency + 0.4×source_type + 0.3×citation_count

+ 0.1  recency boost      (published within last 2 years)
+ 0.1  corroboration      (same claim found in independent source — Voyage AI voyage-3 embeddings, cosine sim > 0.85)
```

Source type lookup (deterministic domain match):

| Domain | Score |
|---|---|
| arxiv.org / ieee.org / nature.com / science.org | 0.9 |
| reuters.com / bbc.com / apnews.com | 0.7 |
| wikipedia.org | 0.6 |
| medium / substack / blogspot / dev.to | 0.3 |
| everything else | 0.5 |

Citation count from Semantic Scholar API, log-normalized: `log(1 + count) / log(1 + 10000)`

**Step 3 — Extract claims** (LLM call 1)
Extracts factual claims, key facts, and best source from top 3 scored results → `ExtractedClaims`

**Step 4 — Gap detection + contradiction check** (LLM call 2)
Checks extracted claims against `active_steps`. Returns `GapAnalysis`:
- `uncovered_steps` — steps not yet addressed
- `contradictions` — conflicting claims
- `topic_too_broad` — should split into sub-topics
- `sub_topics` — suggested angles if too broad
- `all_steps_satisfied` — exit signal

**Exit conditions (checked after each iteration):**
- `all_steps_satisfied AND score ≥ 0.5` → emit `Finding`, done
- `topic_too_broad AND depth < max_depth AND budget > 0` → spawn child researchers via `Send`, emit partial `Finding`
- max iterations (3) reached → emit `Finding` with `incomplete=True`

#### Spawn Controls

| Parameter | Default | Effect |
|---|---|---|
| `depth` | shallow=1, standard=2, deep=3 | Max recursion depth for child researchers |
| `max_concurrent` | 5 | Max parallel researchers per level |
| `max_total_spawns` | 20 | Hard cap on total child researchers spawned |

Budget is passed down per child: `remaining_spawns = parent_remaining - n_children`

#### Claim Registry

Prevents duplicate work across parallel branches. Before starting any topic a researcher:
1. Checks `completed` → finding exists, reuse it, skip
2. Checks `reserved` → in progress by another node, skip
3. Neither → atomically writes own node ID to `reserved`, proceeds

On completion: moves entry from `reserved` to `completed`.

```python
class ClaimRegistry(BaseModel):
    reserved: dict[str, str]        # topic → node_id currently working on it
    completed: dict[str, Finding]   # topic → finished Finding
```

LangGraph checkpointed state handles merge atomicity via a custom reducer.

#### Error Handling

| Failure | Behaviour |
|---|---|
| Tavily API error | Retry once; skip source on second failure |
| Semantic Scholar unavailable | Fall back to source_type score only; citation_count = 0 |
| LLM structured output failure | Fallback to content snippet (extract) / optimistic gap result (gap check) |

#### Output

```python
class Finding(BaseModel):
    claim: str
    source: str
    credibility_score: float
    contradicts: list[str]
    incomplete: bool
    incomplete_reason: str  # "max_depth_reached" | "max_total_spawns_reached" | ""
```

---

### Aggregator

**Model:** Llama 3.1 8B · **LLM calls:** 0–1 · **Output:** `AggregatedFindings` (constructed programmatically)

**Step 1 — Weight incomplete findings** (no LLM)

| `incomplete_reason` | Penalty |
|---|---|
| `""` (complete) | ×1.0 |
| `max_depth_reached` | ×0.8 |
| `max_total_spawns_reached` | ×0.7 |

**Step 2 — Resolve contradictions**

For each pair of conflicting findings, compare credibility scores:
- `|score_A - score_B| ≥ 0.15` → higher score wins, no LLM needed
- `|score_A - score_B| < 0.15` → LLM call via `with_structured_output(ContradictionResolution)` to pick winner
- LLM returns `-1` → flag as unresolved contradiction

**Step 3 — Coverage check** (no LLM)

Match deduplicated findings against `active_steps`. Any step with no matching finding is flagged as `uncovered`.

```python
class AggregatedFindings(BaseModel):
    findings: list[Finding]
    unresolved_contradictions: list[str]
    uncovered_steps: list[str]
```

---

### Writer

**Model:** Llama 3.3 70B · **LLM calls:** 1 · **Streaming:** yes

Receives `AggregatedFindings` and writes a structured report. Output format controlled by `output_format` parameter (`markdown` / `json` / `html`).

Report structure (markdown):
```
# {title}

## {section per active_step}
- claim → evidence → citation (Source: <url>)

## Further Research Required
- [unresolved contradiction]: claim A vs claim B
- [uncovered step]: {step} — no findings retrieved
```

After the token stream completes, the accumulated text is parsed into `FinalReport` using a deterministic regex parser (no extra LLM call):

```python
class FinalReport(BaseModel):
    title: str
    sections: list[ReportSection]   # one per ## heading
    further_research: list[str]

class ReportSection(BaseModel):
    step: str
    claims: list[str]
    sources: list[str]
```

---

## Streaming

`POST /research` returns a single `text/event-stream` response. Two event types flow simultaneously:

| Event | Fired when | Payload |
|---|---|---|
| `updates` | Any node writes to state | `{"<node_name>": {<state_keys_updated>}}` |
| `messages` | Writer emits a token | `{"token": "...", "node": "writer"}` |

**Implementation:**
```python
async for chunk in graph.astream(inputs, stream_mode=["updates", "messages"]):
    event_type, payload = chunk
    yield f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"
```

**Full event sequence for one request:**
```
event: updates   → planner done     {"planner": {"query_type": "technical", "active_steps": [...]}}
event: updates   → researcher done  {"researcher": {"findings": [...]}}   (fires N times, in parallel)
event: updates   → aggregator done  {"aggregator": {"aggregated": {...}}}
event: messages  → writer token     {"token": "Chain", "node": "writer"}  (fires per token)
event: messages  → writer token     {"token": "-of-thought", "node": "writer"}
...
event: updates   → writer done      {"writer": {"report": "...", "final_report": {...}}}
```

**Client responsibilities:**
- `updates` → drive a progress indicator showing active node
- `messages` → typewriter render of the report as it generates
- final `updates` from writer → consume `final_report` as structured JSON

---

## Structured Output — Both Modes

| Node | Mode | Method |
|---|---|---|
| Planner | Without streaming | `llm.with_structured_output(ResearchPlan)` — one-shot typed response |
| Aggregator | Without streaming | `llm.with_structured_output(ContradictionResolution)` — only when scores too close |
| Writer | With streaming | Token stream via `stream_mode="messages"`, then regex parse into `FinalReport` |

---

## LLM Cost Summary

| Node | Model | Calls |
|---|---|---|
| Planner | Llama 3.1 8B (Groq) | 1 |
| Researcher (per loop iteration) | Llama 3.1 8B (Groq) | 2 |
| Aggregator | Llama 3.1 8B (Groq) | 0–1 |
| Writer | Llama 3.3 70B (Groq) | 1 |

Large model budget spent exactly once. All search, scoring, and intermediate reasoning runs on the small model.

---

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Fill in your API keys
```

**Required API keys** — all have free tiers:

| Variable | Service | Free tier |
|---|---|---|
| `GROQ_API_KEY` | console.groq.com | Generous rate limits |
| `TAVILY_API_KEY` | tavily.com | 1,000 searches/month |
| `VOYAGE_API_KEY` | dash.voyageai.com | 200M tokens/month |

```bash
uvicorn app.main:app --reload
```

---

## API Reference

### `POST /research`

**Request:**
```json
{
  "query": "How does retrieval augmented generation work?",
  "output_format": "markdown",
  "depth": "standard",
  "max_concurrent": 5,
  "max_total_spawns": 20
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `query` | string | required | Research question |
| `output_format` | `markdown` \| `json` \| `html` | `markdown` | Report format |
| `depth` | `shallow` \| `standard` \| `deep` | `standard` | Max researcher recursion depth (1 / 2 / 3) |
| `max_concurrent` | int | 5 | Max parallel researchers per level |
| `max_total_spawns` | int | 20 | Hard cap on total child researchers |

**Response:** `text/event-stream` — `updates` and `messages` events (see Streaming section)

**Example:**
```bash
curl -N -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "How does RAG work?", "depth": "standard"}'
```

### `GET /health`

```json
{"status": "ok"}
```

---

## Design Decisions

### LangGraph over a plain async orchestrator

The researcher nodes need to fan-out dynamically (number of branches isn't known until the planner runs), fan back in cleanly (aggregator must wait for *all* branches including recursively spawned children), and stream two different event types simultaneously. LangGraph's `Send` API, state reducers, and `stream_mode=["updates", "messages"]` handle all three natively. A hand-rolled async orchestrator would need to re-implement all of that.

### Small model everywhere, large model once

Every intermediate step (classify, extract claims, detect gaps, resolve contradictions) is a narrow, structured task with a tight schema. Llama 3.1 8B on Groq handles these reliably and fast. The writer is the only step that requires open-ended prose generation with inline citations across a large context — that's where the 70B model earns its cost.

### Groq for inference

Groq's LPU gives sub-second first-token latency on Llama 3.1 8B. In a research loop that calls the model 2× per iteration × N researchers × up to 3 iterations, latency compounds. Any GPU-based provider would make the total pipeline noticeably slower.

### LangGraph `Send` API for recursive spawning

Rather than pre-allocating a fixed set of researcher nodes, `Send` dispatches researcher instances at runtime — first from the planner's conditional edge, then recursively from within each researcher node via `Command(goto=[Send(...)])`. This means the graph scales to the actual breadth of the query, not a worst-case pre-allocated pool.

### State reducers for parallel fan-in

Parallel researcher branches each write to the same state keys (`findings`, `claim_registry`, `spawn_count`). Instead of locks or a coordinator node, each key has an annotated reducer (`operator.add` for lists and ints, a custom merge function for the registry). LangGraph merges branch outputs automatically between supersteps.

### Claim registry for deduplication

When multiple researchers are spawned for overlapping angles, the registry prevents duplicate work. A topic goes through three states: unclaimed → `reserved` (a node is working on it) → `completed` (finding stored). LangGraph's sequential state merge between supersteps provides the atomicity guarantee — no explicit locking needed.

### Credibility formula over simple ranking

Tavily returns results ranked by its own relevance model, which doesn't account for source authority, recency, or corroboration. The custom formula re-ranks by domain type, Semantic Scholar citation count, and publication date — weighted differently per query type (citation count matters more for technical queries; recency matters more for news). This means the LLM extracts claims from actually authoritative sources rather than just the most keyword-relevant ones.

### Voyage AI embeddings for corroboration (not string match)

Two sources might report the same fact with completely different phrasing. String overlap would miss that. Embedding the claim and comparing cosine similarity (threshold 0.85) against existing claims from different domains catches semantic duplicates and gives a corroboration boost, which tightens the credibility score.

### Semantic Scholar for citation count

Citation count is the strongest available proxy for academic authority. Semantic Scholar's public API is free and covers most papers on arxiv, IEEE, ACM, and Nature. The count is log-normalized (`log(1+n) / log(1+10000)`) so highly-cited papers don't dominate the score entirely.

### Retry with authoritative-source suffix

If the first search iteration returns low-credibility results (score < 0.5), the next iteration adds `site:arxiv.org OR site:ieee.org` (or equivalent for news/general) to the query. This targets Tavily's index toward high-quality domains without changing the search interface — the `SearchProvider` protocol is unaware of this logic.

### `SearchProvider` protocol

Tavily is the default but the researcher node depends only on the `SearchProvider` protocol (`async def search(query) -> list[SearchResult]`). Swapping to Perplexity, Exa, or a local index requires implementing one method and passing it in — no changes to the researcher.

### SSE over WebSockets

The communication is server-to-client only — the client sends one request and receives a stream of events. SSE is the right primitive for this: it works over plain HTTP, reconnects automatically, and doesn't require a persistent bidirectional socket. FastAPI's `StreamingResponse` with `media_type="text/event-stream"` is sufficient.

### Deterministic regex parse for `FinalReport`

The writer's output structure is fully predictable (`##` headings, inline `(Source: url)` annotations). Parsing it with a second LLM call adds latency, burns tokens, and introduces flakiness (Llama 3.1 8B's tool-calling is unreliable on the first attempt). A 30-line regex parser is instant, always correct, and has no failure mode.

### Two structured output modes side by side

The planner and aggregator use `with_structured_output()` — no streaming, one-shot typed objects. The writer streams tokens first (for the typewriter UI effect), then the result is parsed into `FinalReport` after the stream completes. Both modes are present in the same codebase, demonstrating the tradeoff: structured output without streaming gives you a clean object immediately but blocks the UI; structured output with streaming lets you render progressively but requires a parse step at the end.

---

## Project Structure

```
app/
├── main.py              # FastAPI app + SSE event generator
├── graph.py             # LangGraph StateGraph wiring
├── state.py             # ResearchState TypedDict + all Pydantic schemas
├── nodes/
│   ├── planner.py       # Query classification, ResearchPlan structured output
│   ├── researcher.py    # Search loop, credibility scoring, Send-based spawning
│   ├── aggregator.py    # Penalty weighting, contradiction resolution, coverage check
│   └── writer.py        # Streaming report generation + FinalReport regex parse
├── search/
│   ├── provider.py      # SearchProvider protocol (swap implementations freely)
│   └── tavily.py        # Tavily implementation with retry
└── scoring/
    └── credibility.py   # Source type · Semantic Scholar · recency · Voyage AI embeddings
```
