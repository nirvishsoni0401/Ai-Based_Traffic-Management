"""
config.py — Central configuration loaded from .env / environment.
All other modules import from here so nothing is hard-coded.
"""
from __future__ import annotations
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


def _int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default


def _float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


# ─── Models ──────────────────────────────────────────────────────────────────
YOLO_MODEL_PATH   = BASE_DIR / _env("YOLO_MODEL_PATH",  "models/yolov8n.pt")
PLATE_MODEL_PATH  = BASE_DIR / _env("PLATE_MODEL_PATH", "models/best.pt")

# ─── Video Sources ────────────────────────────────────────────────────────────
def _source(key: str, fallback: str) -> str | int:
    val = _env(key, fallback)
    try:
        return int(val)   # webcam index
    except ValueError:
        return val        # file path / RTSP URL

LANE_SOURCES: list[str | int] = [
    _source("LANE_0_SOURCE", "0"),
    _source("LANE_1_SOURCE", "sample_videos/lane1.mp4"),
    _source("LANE_2_SOURCE", "sample_videos/lane2.mp4"),
    _source("LANE_3_SOURCE", "sample_videos/lane3.mp4"),
]

# ─── Detection ───────────────────────────────────────────────────────────────
DETECTION_CONF  = _float("DETECTION_CONFIDENCE", 0.4)
PLATE_CONF      = _float("PLATE_CONFIDENCE", 0.5)
DEVICE          = _env("DEVICE", "auto")
FRAME_SKIP      = _int("FRAME_SKIP", 2)
TARGET_FPS      = _int("TARGET_FPS", 30)
MODEL_IMG_SIZE  = _int("MODEL_IMG_SIZE", 640)
USE_FP16        = _env("USE_FP16", "True").lower() in ("true", "1", "yes")
OCR_WORKERS     = _int("OCR_WORKERS", 2)

ENABLE_VISUALIZATION = _env("ENABLE_VISUALIZATION", "True").lower() in ("true", "1", "yes")
QUEUE_SIZE_FRAMES = _int("QUEUE_SIZE_FRAMES", 2)
QUEUE_SIZE_VIZ    = _int("QUEUE_SIZE_VIZ", 2)

# Vehicle classes in COCO that YOLOv8n knows
VEHICLE_CLASS_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
EMERGENCY_LABELS  = {"ambulance", "fire truck", "police car"}

# ─── MongoDB ──────────────────────────────────────────────────────────────────
MONGO_URI              = _env("MONGO_URI", "")
MONGO_DB               = _env("MONGO_DB", "smart_traffic")
MONGO_COL_VIOLATIONS   = _env("MONGO_COLLECTION_VIOLATIONS", "violations")
MONGO_COL_VEHICLES     = _env("MONGO_COLLECTION_VEHICLES",   "vehicles")

# ─── Traffic Signal ───────────────────────────────────────────────────────────
BASE_GREEN_TIME                = _int("BASE_GREEN_TIME", 10)
MAX_GREEN_TIME                 = _int("MAX_GREEN_TIME", 40)
VEHICLES_PER_STEP              = _int("VEHICLES_PER_STEP", 8)
TIME_PER_STEP                  = _int("TIME_PER_STEP", 5)
EMERGENCY_VIOLATION_SUPPRESS   = _int("EMERGENCY_VIOLATION_SUPPRESS", 5)

# ─── API ─────────────────────────────────────────────────────────────────────
API_HOST = _env("API_HOST", "0.0.0.0")
API_PORT = _int("API_PORT", 8000)

# ─── Paths ───────────────────────────────────────────────────────────────────
CAPTURES_DIR = BASE_DIR / _env("CAPTURES_DIR", "captures")
CAPTURES_DIR.mkdir(parents=True, exist_ok=True)

LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

NUM_LANES = 4
