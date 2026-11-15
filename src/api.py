"""FastAPI backend — exposes the research agent as a REST API with OpenAPI docs."""

import os
import time
import asyncio
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from src.agent.graph import build_graph, decompose_query, search_node, evaluate_node, synthesize_node
from src.agent.models import ResearchReport, SourceModel

# ── App setup ────────────────────────────────────────────────────
app = FastAPI(
    title="Deep Research Agent API",
    description="AI-powered research with cited sources — LangGraph + Gemini + Tavily",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response schemas ───────────────────────────────────
class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=5, max_length=1000, description="The research question")
    depth: str = Field(default="standard", pattern="^(quick|standard|deep)$")
    max_iterations: int = Field(default=3, ge=1, le=10)


class ResearchResponse(BaseModel):
    query: str
    report: str
    sources: list[dict]
    metrics: dict


class HealthResponse(BaseModel):
    status: str
    version: str
    gemini_key_set: bool
    tavily_key_set: bool


# ── In-memory job store (swap for Redis in production) ───────────
jobs: dict[str, dict] = {}


# ── Routes ───────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        version="2.0.0",
        gemini_key_set=bool(os.getenv("GEMINI_API_KEY")),
        tavily_key_set=bool(os.getenv("TAVILY_API_KEY")),
    )


@app.post("/research", response_model=ResearchResponse)
async def research(req: ResearchRequest):
    """Run a synchronous research pass and return the full report."""
    _check_keys()

    depth_map = {"quick": 2, "standard": 3, "deep": 5}
    max_iter = depth_map.get(req.depth, 3)

    start = time.time()
    graph = build_graph()
    initial_state = _make_initial_state(req.query, max_iter)
    result = graph.invoke(initial_state)
    elapsed = time.time() - start

    sources_raw = result.get("sources", [])
    validated_sources = [SourceModel(**s).model_dump() for s in sources_raw]

    report_obj = ResearchReport(
        query=req.query,
        sub_queries=result.get("sub_queries", []),
        report_markdown=result.get("report", ""),
        sources=[SourceModel(**s) for s in sources_raw],
        total_iterations=result.get("iteration", 0),
        research_time_seconds=elapsed,
    )

    return ResearchResponse(
        query=req.query,
        report=report_obj.report_markdown,
        sources=validated_sources,
        metrics=report_obj.to_export_dict()["metrics"],
    )


@app.post("/research/async")
async def research_async(req: ResearchRequest, bg: BackgroundTasks):
    """Kick off a background research job. Returns a job_id to poll."""
    _check_keys()
    job_id = f"job_{datetime.now().strftime('%Y%m%d%H%M%S')}_{hash(req.query) % 10000}"
    jobs[job_id] = {"status": "running", "result": None}
    bg.add_task(_run_job, job_id, req)
    return {"job_id": job_id, "status": "running"}


@app.get("/research/status/{job_id}")
async def research_status(job_id: str):
    """Poll the status of an async research job."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


# ── Helpers ──────────────────────────────────────────────────────
def _check_keys():
    if not os.getenv("GEMINI_API_KEY") or not os.getenv("TAVILY_API_KEY"):
        raise HTTPException(500, "GEMINI_API_KEY and TAVILY_API_KEY must be set")


def _make_initial_state(query: str, max_iter: int) -> dict:
    return {
        "query": query,
        "sub_queries": [],
        "current_sub_query": "",
        "findings": [],
        "sources": [],
        "iteration": 0,
        "max_iterations": max_iter,
        "report": "",
        "status": "started",
        "error": "",
    }


def _run_job(job_id: str, req: ResearchRequest):
    depth_map = {"quick": 2, "standard": 3, "deep": 5}
    max_iter = depth_map.get(req.depth, 3)
    try:
        graph = build_graph()
        result = graph.invoke(_make_initial_state(req.query, max_iter))
        jobs[job_id] = {"status": "completed", "result": result.get("report", "")}
    except Exception as e:
        jobs[job_id] = {"status": "failed", "error": str(e)}


# ── Entrypoint ───────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)

