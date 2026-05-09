"""
EMO — FastAPI backend for the Mixture-of-Experts Emergent Modularity demo.

Based on: "EMO: Pretraining Mixture of Experts for Emergent Modularity"
(arXiv:2605.06663, AI2)

Port: 8005
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import database as db
from engine import (
    EMOAgent,
    Domain,
    RoutingMode,
    NUM_TOTAL_EXPERTS,
    ACTIVE_PER_INPUT,
    EXPERT_CAPACITY,
)

# ---------------------------------------------------------------------------
# Globals
# ---------------------------------------------------------------------------

agent = EMOAgent(seed=42)
STATIC_DIR = Path(__file__).parent / "static"
DOMAINS = [d.name for d in Domain]

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Lifespan — run initial training so experts are specialized
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.init_db()
    # Pre-train so expert clusters are meaningful on first load
    list(agent.train(num_steps=30, docs_per_step=16))
    yield


app = FastAPI(title="EMO-MoE", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class RouteRequest(BaseModel):
    text: str = "Implement a binary search tree with O(log n) insertion."
    domain: str = "CODE"

class TrainRequest(BaseModel):
    num_steps: int = 50
    docs_per_step: int = 16

class BenchmarkRequest(BaseModel):
    retention_levels: Optional[List[float]] = None

class ComposeRequest(BaseModel):
    expert_ids: List[int] = [0, 1, 2, 3, 4, 5, 6, 7]

class FindOptimalRequest(BaseModel):
    domains: List[str] = ["CODE", "MATH"]
    budget: int = 16

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/stats")
async def get_stats():
    db_stats = await db.get_stats()
    state = agent.get_state()
    # Expert cluster counts
    expert_map = agent.get_expert_map()
    cluster_counts: Dict[str, int] = {}
    for e in expert_map:
        c = e.get("domain_cluster") or "unassigned"
        cluster_counts[c] = cluster_counts.get(c, 0) + 1

    return {
        **db_stats,
        "num_experts": state["num_experts"],
        "top_k": state["top_k"],
        "training_steps": state["step_count"],
        "total_params_b": round(state["total_params"] / 1e9, 1),
        "active_params_b": round(state["active_params"] / 1e9, 1),
        "domains": DOMAINS,
        "cluster_counts": cluster_counts,
    }


@app.get("/api/experts")
async def get_experts():
    return agent.get_expert_map()


@app.get("/api/experiments")
async def get_experiments(limit: int = Query(20)):
    return await db.get_experiments(limit)


@app.post("/api/route")
async def route_document(req: RouteRequest):
    try:
        domain = Domain[req.domain]
    except KeyError:
        return {"error": f"Unknown domain: {req.domain}. Valid: {DOMAINS}"}

    routing = agent.route_document(req.text, domain)

    result = {
        "selected_experts": routing.selected_experts,
        "gating_weights": routing.gating_weights,
        "routing_entropy": round(routing.routing_entropy, 4),
        "domain_alignment": round(routing.domain_alignment, 4),
        "domain": req.domain,
        "text_preview": req.text[:100],
    }

    await db.save_experiment("route", {"domain": req.domain}, result, _now())
    return result


@app.post("/api/train")
async def train(req: TrainRequest):
    curve = []
    for tr in agent.train(req.num_steps, req.docs_per_step):
        curve.append({
            "step": tr.step,
            "loss": tr.loss,
            "routing_entropy": tr.routing_entropy,
            "load_balance": tr.load_balance,
            "domain_alignment": tr.domain_alignment,
        })

    # Sample for frontend (max 50 points)
    step = max(1, len(curve) // 50)
    sampled = curve[::step]

    summary = {
        "steps": len(curve),
        "final_loss": curve[-1]["loss"] if curve else 0,
        "final_alignment": curve[-1]["domain_alignment"] if curve else 0,
    }

    await db.save_experiment("train", {"num_steps": req.num_steps}, summary, _now(), curve)

    return {"summary": summary, "curve": sampled}


@app.post("/api/benchmark")
async def benchmark(req: BenchmarkRequest):
    levels = req.retention_levels or [1.0, 0.75, 0.5, 0.25, 0.125]
    results = agent.benchmark_subsets(levels)

    # Serialize SubsetResult objects
    serialized: Dict[str, Dict] = {}
    for mode, level_results in results.items():
        serialized[mode] = {}
        for pct, sr in level_results.items():
            serialized[mode][str(pct)] = {
                "retention_pct": sr.retention_pct,
                "active_experts": sr.active_experts,
                "total_experts": sr.total_experts,
                "overall_accuracy": sr.overall_accuracy,
                "per_domain_accuracy": {d.name: v for d, v in sr.per_domain_accuracy.items()},
                "active_params": sr.active_params,
                "memory_gb": sr.memory_gb,
            }

    await db.save_experiment("benchmark", {"levels": levels}, {"levels": levels}, _now())

    return {
        "results": serialized,
        "retention_levels": levels,
        "domains": DOMAINS,
    }


@app.post("/api/compose")
async def compose(req: ComposeRequest):
    result = agent.compose_experts(req.expert_ids)

    serialized = {
        "expert_ids": result.expert_ids,
        "overall_quality": result.overall_quality,
        "per_domain_quality": {d.name: v for d, v in result.per_domain_quality.items()},
        "active_params": result.active_params,
        "memory_gb": round(result.active_params * 2 / 1e9, 2),  # FP16
        "num_experts": len(result.expert_ids),
    }

    await db.save_experiment("compose", {"expert_ids": req.expert_ids}, serialized, _now())
    return serialized


@app.post("/api/find-optimal")
async def find_optimal(req: FindOptimalRequest):
    try:
        domains = [Domain[d] for d in req.domains]
    except KeyError as e:
        return {"error": f"Unknown domain: {e}. Valid: {DOMAINS}"}

    expert_ids = agent.find_optimal(domains, req.budget)

    # Test the composition
    composition = agent.compose_experts(expert_ids)

    result = {
        "target_domains": req.domains,
        "budget": req.budget,
        "selected_expert_ids": expert_ids,
        "overall_quality": composition.overall_quality,
        "per_domain_quality": {d.name: v for d, v in composition.per_domain_quality.items()},
        "memory_gb": round(composition.active_params * 2 / 1e9, 2),
    }

    await db.save_experiment("find_optimal", {"domains": req.domains, "budget": req.budget}, result, _now())
    return result


@app.post("/api/compare-routing")
async def compare_routing():
    comparison = agent.compare_routing_modes()
    await db.save_experiment("compare_routing", {}, comparison, _now())
    return comparison


@app.post("/api/reset")
async def reset():
    agent.reset()
    list(agent.train(num_steps=30, docs_per_step=16))  # Re-train
    await db.reset_db()
    return {"status": "reset"}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8005, reload=False)
