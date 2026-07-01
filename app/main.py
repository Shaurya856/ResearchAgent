from __future__ import annotations

import json
import os
from typing import AsyncIterator, Literal

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

load_dotenv()

from app.graph import graph  # noqa: E402 — must load after dotenv

app = FastAPI(title="Multi-LLM Research Framework")

_DEPTH_MAP = {
    "shallow": 1,
    "standard": 2,
    "deep": 3,
}


class ResearchRequest(BaseModel):
    query: str
    output_format: Literal["markdown", "json", "html"] = "markdown"
    depth: Literal["shallow", "standard", "deep"] = "standard"
    max_concurrent: int = Field(default=5, ge=1, le=20)
    max_total_spawns: int = Field(default=20, ge=1, le=100)


async def _event_generator(request: ResearchRequest) -> AsyncIterator[str]:
    inputs = {
        "query": request.query,
        "output_format": request.output_format,
        "depth": _DEPTH_MAP[request.depth],
        "max_concurrent": request.max_concurrent,
        "max_total_spawns": request.max_total_spawns,
        "findings": [],
        "spawn_count": 0,
    }

    async for chunk in graph.astream(inputs, stream_mode=["updates", "messages"]):
        event_type, payload = chunk

        if event_type == "updates":
            serialisable = {}
            for node_name, node_updates in payload.items():
                if not isinstance(node_updates, dict):
                    serialisable[node_name] = {"value": str(node_updates)}
                    continue
                safe = {}
                for k, v in node_updates.items():
                    try:
                        v_out = v.model_dump() if hasattr(v, "model_dump") else v
                        json.dumps(v_out, default=str)
                        safe[k] = v_out
                    except Exception:
                        safe[k] = str(v)
                serialisable[node_name] = safe
            yield f"event: updates\ndata: {json.dumps(serialisable, default=str)}\n\n"

        elif event_type == "messages":
            # Token-level streaming from writer node
            msg_chunk, metadata = payload
            token = getattr(msg_chunk, "content", "")
            if token:
                yield f"event: messages\ndata: {json.dumps({'token': token, 'node': metadata.get('langgraph_node', '')})}\n\n"


@app.post("/research")
async def research(request: ResearchRequest) -> StreamingResponse:
    return StreamingResponse(
        _event_generator(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
