"""
FastAPI server exposing the Clinical Decision Support environment
via the OpenEnv REST / WebSocket interface.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from env import ClinicalDecisionEnv
from models import ClinicalAction, ClinicalObservation, ClinicalState, TaskConfig
from tasks import get_task

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("clinical_env_server")

# ── Global env instance ──────────────────────────────────────────────────────
_env: Optional[ClinicalDecisionEnv] = None
_task_level: str = os.getenv("TASK_LEVEL", "medium")


def _get_env() -> ClinicalDecisionEnv:
    global _env
    if _env is None:
        config = get_task(_task_level)
        _env = ClinicalDecisionEnv(task_config=config)
    return _env


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise the environment on startup."""
    logger.info("Starting Clinical Decision Support Environment server …")
    _get_env()
    yield
    logger.info("Shutting down server …")


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Integrated Clinical Decision Support System",
    description="OpenEnv RL environment for hospital patient management.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "healthy"}


# ── Reset ─────────────────────────────────────────────────────────────────────
@app.post("/reset", response_model=ClinicalObservation)
def reset(task_level: Optional[str] = None):
    """Reset the environment, optionally switching task difficulty."""
    global _env, _task_level
    if task_level is not None:
        _task_level = task_level
    config = get_task(_task_level)
    _env = ClinicalDecisionEnv(task_config=config)
    obs = _env.reset()
    logger.info(f"Environment reset with task={_task_level}")
    return obs


# ── Step ──────────────────────────────────────────────────────────────────────
@app.post("/step", response_model=ClinicalObservation)
def step(action: ClinicalAction):
    """Execute one action and return the resulting observation."""
    env = _get_env()
    obs = env.step(action)
    return obs


# ── State ─────────────────────────────────────────────────────────────────────
@app.get("/state", response_model=ClinicalState)
def state():
    """Return current episode state / metadata."""
    env = _get_env()
    return env.state()


# ── Static Frontend Mount ─────────────────────────────────────────────────────
# This acts as a catch-all for unmatched routes, so it's placed last.
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")


# ── Entrypoint ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
