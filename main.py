"""
main.py
────────
Smart Traffic Monitoring System — Entry Point

Start-up sequence:
  1. Load config from .env
  2. Initialise shared components (SignalController, EmergencyHandler, MongoDB)
  3. Start one LanePipeline thread per lane
  4. Connect to MongoDB Atlas
  5. Start FastAPI via uvicorn (event loop drives violation logger)

Stop:
  Ctrl-C → graceful shutdown of all threads.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock

# --- Bypass AppLocker DLL Block for Matplotlib ---
# We inject a fake matplotlib into sys.modules so Ultralytics can import it 
# without triggering the Windows Defender Application Control block.
sys.modules['matplotlib'] = MagicMock()
sys.modules['matplotlib.pyplot'] = MagicMock()
sys.modules['matplotlib.colors'] = MagicMock()
sys.modules['matplotlib.axes'] = MagicMock()
sys.modules['matplotlib.figure'] = MagicMock()
sys.modules['matplotlib.patches'] = MagicMock()
sys.modules['matplotlib.ticker'] = MagicMock()
sys.modules['matplotlib.scale'] = MagicMock()
# -------------------------------------------------

import asyncio
import queue
import signal
import sys
import threading
import time

import uvicorn

import config
from signal_control.signal_controller import SignalController
from emergency.emergency_handler import EmergencyHandler
from database.mongo_client import MongoDBClient
from pipeline.lane_pipeline import LanePipeline
from api.server import create_app
from utils.logger import logger


# ── Shared objects ─────────────────────────────────────────────────────────────
signal_ctrl     = SignalController(num_lanes=config.NUM_LANES)
violation_queue: queue.Queue = queue.Queue()
db              = MongoDBClient()
emergency       = EmergencyHandler(signal_ctrl)

pipelines: list[LanePipeline] = [
    LanePipeline(
        lane_id=i,
        source=config.LANE_SOURCES[i],
        signal_controller=signal_ctrl,
        emergency_handler=emergency,
        violation_queue=violation_queue,
    )
    for i in range(config.NUM_LANES)
]


# ── Signal tick thread ─────────────────────────────────────────────────────────

def _signal_tick_loop(stop: threading.Event) -> None:
    """
    Periodically push vehicle counts into SignalController.
    Runs at 1 Hz — signal decisions don't need sub-second precision.
    """
    while not stop.is_set():
        counts = []
        for p in pipelines:
            state = p.get_state()
            counts.append(state.count if state else 0)
        signal_ctrl.update(counts)
        time.sleep(1.0)


# ── Entry ──────────────────────────────────────────────────────────────────────

async def main() -> None:
    logger.info("═" * 60)
    logger.info("  🚦 Smart Traffic Monitoring System starting …")
    logger.info("═" * 60)

    # Connect to MongoDB
    await db.connect()

    # Start lane pipelines
    for p in pipelines:
        p.start()
    logger.info(f"Started {config.NUM_LANES} lane pipelines.")

    # Start signal tick thread
    _stop = threading.Event()
    tick_thread = threading.Thread(
        target=_signal_tick_loop,
        args=(_stop,),
        name="signal-tick",
        daemon=True,
    )
    tick_thread.start()
    logger.info("Signal tick thread started.")

    # Build FastAPI app
    app = create_app(pipelines, signal_ctrl, violation_queue, db)

    # Configure uvicorn
    server_cfg = uvicorn.Config(
        app,
        host=config.API_HOST,
        port=config.API_PORT,
        log_level="warning",
    )
    server = uvicorn.Server(server_cfg)

    logger.info(
        f"Dashboard → http://{config.API_HOST}:{config.API_PORT}"
        f"  (or http://localhost:{config.API_PORT})"
    )
    logger.info("Press Ctrl-C to stop.")

    # Graceful shutdown on SIGINT/SIGTERM
    def _shutdown(signum, frame):
        logger.info("Shutdown signal received …")
        _stop.set()
        for p in pipelines:
            p.stop()
        server.should_exit = True

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    await server.serve()

    await db.close()
    logger.info("System stopped.")


if __name__ == "__main__":
    asyncio.run(main())
