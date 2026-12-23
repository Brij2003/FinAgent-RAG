"""Web API and chat page for the 10-K question answering agents.

Run locally: uvicorn web.app:app --reload
"""

import json
import logging
import os
import queue
import threading
import time
from collections import OrderedDict, defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agents.agent_system import run_agent_query
from src.index.vector_index import load_index
from src.llm import gemini_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("web")

STATIC = Path(__file__).parent / "static"
PER_IP_HOURLY = int(os.environ.get("PER_IP_HOURLY", "10"))
DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "100"))
CACHE_SIZE = 200

app = FastAPI(title="FinAgent RAG", docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class Limiter:
    """In-memory limits that protect the Gemini quota. The daily cap covers all visitors."""

    def __init__(self, per_ip: int, daily: int) -> None:
        self.per_ip, self.daily = per_ip, daily
        self.hits: Dict[str, Deque[float]] = defaultdict(deque)
        self.day, self.used = "", 0
        self.lock = threading.Lock()

    def take(self, ip: str) -> Optional[str]:
        """Count one question; return a message when it is not allowed."""
        now, today = time.time(), time.strftime("%Y-%m-%d", time.gmtime())
        with self.lock:
            if today != self.day:
                self.day, self.used = today, 0
                self.hits.clear()
            hits = self.hits[ip]
            while hits and hits[0] < now - 3600:
                hits.popleft()
            if len(hits) >= self.per_ip:
                return "You've reached the hourly question limit for this demo. Please try again later."
            if self.used >= self.daily:
                return "This demo has reached its question limit for today. Please try again tomorrow."
            hits.append(now)
            self.used += 1
        return None


limiter = Limiter(PER_IP_HOURLY, DAILY_LIMIT)
running = threading.Semaphore(2)  # agent runs at a time, to stay inside 512 MB
cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
cache_lock = threading.Lock()


class Question(BaseModel):
    query: str = Field(min_length=5, max_length=400)


def client_ip(request: Request) -> str:
    # Behind Render's proxy the visitor is the first address in X-Forwarded-For.
    # It can be spoofed, which is why the daily cap does not depend on it.
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def shape_result(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Keep what the page needs. Excerpt numbers stay as the model cited them."""
    cited = set(raw.get("citations") or [])
    sources: List[Dict[str, Any]] = [
        {
            "n": i,
            "company": s.get("company"),
            "year": s.get("year"),
            "section": s.get("section") or "",
            "excerpt": s.get("excerpt", ""),
            "url": s.get("source_url") or "",
            "cited": i in cited,
        }
        for i, s in enumerate(raw.get("sources") or [], start=1)
    ]
    return {
        "answer": str(raw.get("answer", "")),
        "reasoning": str(raw.get("reasoning", "")),
        "sources": sources,
        "sub_queries": raw.get("sub_queries") or [],
    }


def sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_answer(query: str, key: str) -> Iterator[str]:
    """Run the agents in a thread and stream each step to the browser."""
    events: "queue.Queue[tuple[str, Dict[str, Any]]]" = queue.Queue()

    def work() -> None:
        try:
            with running:
                raw = run_agent_query(
                    query, top_k=6, on_progress=lambda a, m: events.put(("step", {"agent": a, "message": m}))
                )
            if raw.get("parse_error"):
                raise ValueError("model output was not valid JSON")
            result = shape_result(raw)
            with cache_lock:
                cache[key] = result
                while len(cache) > CACHE_SIZE:
                    cache.popitem(last=False)
            events.put(("answer", result))
        except Exception:
            logger.exception("Question failed")
            events.put(("failed", {"message": "The AI service didn't return an answer. Please try again in a minute."}))

    threading.Thread(target=work, daemon=True).start()
    while True:
        try:
            event, data = events.get(timeout=15)
        except queue.Empty:
            yield ": keep-alive\n\n"
            continue
        yield sse(event, data)
        if event != "step":
            return


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    emb, _, metas = load_index()
    return {
        "ok": emb is not None and bool(gemini_client.GOOGLE_API_KEY),
        "chunks": len(metas),
        "filings": sorted({f"{m['ticker']} {m['year']}" for m in metas}),
        "llm_configured": bool(gemini_client.GOOGLE_API_KEY),
    }


@app.post("/api/ask")
def ask(body: Question, request: Request) -> StreamingResponse:
    query = " ".join(body.query.split())
    key = query.lower()
    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

    with cache_lock:
        cached = cache.get(key)
        if cached:
            cache.move_to_end(key)
    if cached:
        return StreamingResponse(iter([sse("answer", cached)]), media_type="text/event-stream", headers=headers)

    if load_index()[0] is None:
        raise HTTPException(503, "The filings haven't been indexed on this server yet.")
    if not gemini_client.GOOGLE_API_KEY:
        raise HTTPException(503, "The AI service isn't configured on this server yet.")
    blocked = limiter.take(client_ip(request))
    if blocked:
        raise HTTPException(429, blocked)
    return StreamingResponse(stream_answer(query, key), media_type="text/event-stream", headers=headers)
