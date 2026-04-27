"""
api/server.py
──────────────
FastAPI backend.

REST endpoints:
  GET  /api/status          → system health & per-lane summary
  GET  /api/violations      → recent violations from MongoDB
  GET  /api/signals         → current signal state for all 4 lanes
  GET  /api/counts          → vehicle counts per lane
  POST /api/signal/override → manually override a signal (testing)

WebSocket:
  WS   /ws/frames           → streams FrameResults as JSON (1 msg per frame cycle)
"""
from __future__ import annotations

import asyncio
import json
import queue
import time
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

import config
from database.mongo_client import MongoDBClient
from utils.logger import logger

# These are set by main.py before the server starts
_pipelines: list  = []          # list[LanePipeline]
_signal_ctrl      = None        # SignalController
_violation_queue: queue.Queue | None = None
_db: MongoDBClient | None = None


def create_app(pipelines, signal_ctrl, violation_q, db) -> FastAPI:
    global _pipelines, _signal_ctrl, _violation_queue, _db
    _pipelines       = pipelines
    _signal_ctrl     = signal_ctrl
    _violation_queue = violation_q
    _db              = db

    app = FastAPI(title="Smart Traffic Monitor", version="1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Static files ───────────────────────────────────────────────────────────
    import os
    static_path = os.path.join(os.path.dirname(__file__), "..", "dashboard", "static")
    app.mount("/static", StaticFiles(directory=static_path), name="static")

    # ── Background task: drain violation queue → MongoDB ──────────────────────
    @app.on_event("startup")
    async def _start_violation_logger():
        asyncio.create_task(_violation_logger())

    # ── REST endpoints ─────────────────────────────────────────────────────────

    @app.get("/", response_class=HTMLResponse)
    async def dashboard():
        with open(
            os.path.join(os.path.dirname(__file__), "..", "dashboard", "templates", "index.html"),
            encoding="utf-8"
        ) as f:
            return HTMLResponse(content=f.read())

    @app.get("/api/status")
    async def status():
        lanes = []
        for p in _pipelines:
            state = p.get_state()
            lanes.append({
                "lane_id":      p.lane_id,
                "count":        state.count if state else 0,
                "signal":       state.signal_state if state else "RED",
                "fps":          state.fps if state else 0,
                "emergency":    state.emergency if state else False,
                "tracked":      len(state.tracked) if state else 0,
            })
        return {"lanes": lanes, "timestamp": time.time()}

    @app.get("/api/violations")
    async def violations(limit: int = 20):
        if _db:
            data = await _db.get_recent_violations(limit=limit)
            return {"violations": data if data is not None else []}
        return {"violations": [], "error": "DB not configured"}

    @app.get("/api/signals")
    async def signals():
        if _signal_ctrl:
            return {"signals": _signal_ctrl.get_states()}
        return {"signals": []}

    @app.get("/api/counts")
    async def counts():
        result = {}
        for p in _pipelines:
            s = p.get_state()
            result[f"lane_{p.lane_id}"] = s.count if s else 0
        return result

    @app.post("/api/signal/override/{lane_id}")
    async def signal_override(lane_id: int):
        if _signal_ctrl and 0 <= lane_id < config.NUM_LANES:
            _signal_ctrl.emergency_override(lane_id)
            return {"ok": True, "lane_id": lane_id}
        return {"ok": False, "error": "Invalid lane"}

    # ── WebSocket live feed ────────────────────────────────────────────────────

    @app.websocket("/ws/frames")
    async def ws_frames(websocket: WebSocket):
        await websocket.accept()
        logger.info("Dashboard WebSocket connected.")
        try:
            while True:
                payload: dict[str, Any] = {
                    "ts":      time.time(),
                    "lanes":   [],
                    "signals": _signal_ctrl.get_states() if _signal_ctrl else [],
                }
                for p in _pipelines:
                    state = p.get_state()
                    if state:
                        payload["lanes"].append({
                            "lane_id":    state.lane_id,
                            "frame_b64":  state.frame_b64,
                            "count":      state.count,
                            "signal":     state.signal_state,
                            "emergency":  state.emergency,
                            "fps":        state.fps,
                            "violations": state.violations,
                            "plates":     {str(k): v for k, v in state.plates.items()},
                        })
                await websocket.send_text(json.dumps(payload))
                await asyncio.sleep(0.1)   # ~10 fps dashboard refresh
        except WebSocketDisconnect:
            logger.info("Dashboard WebSocket disconnected.")

    return app


# ── Background violation logger ────────────────────────────────────────────────

async def _violation_logger():
    """Drain the synchronous violation queue and persist to MongoDB."""
    while True:
        await asyncio.sleep(0.2)
        if _violation_queue is None or _db is None:
            continue
        while not _violation_queue.empty():
            try:
                event = _violation_queue.get_nowait()
                await _db.log_violation(event)
            except queue.Empty:
                break
            except Exception as exc:
                logger.error(f"Violation logging error: {exc}")
