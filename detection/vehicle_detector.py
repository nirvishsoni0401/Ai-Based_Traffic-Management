"""
detection/vehicle_detector.py
─────────────────────────────
YOLOv8n-based vehicle detector.

Responsibilities:
  • Load YOLOv8n once (thread-safe singleton pattern)
  • Run inference on a frame
  • Filter to vehicle classes only (car, motorcycle, bus, truck)
  • Return structured Detection namedtuples

Threading: The YOLO model itself is NOT thread-safe for concurrent forward()
calls. Each worker thread should instantiate its own VehicleDetector.
"""
from __future__ import annotations

import numpy as np
from typing import Optional

from ultralytics import YOLO

import config
from utils.logger import logger
from emergency.ambulance_detector import AmbulanceDetector
from models.tracked_vehicle import TrackedVehicle

class VehicleDetector:
    """
    Thin wrapper around Ultralytics YOLO that:
      1. Resolves the best available device (CUDA → MPS → CPU)
      2. Filters detections to vehicle classes
      3. Flags emergency vehicles by label matching
    """

    def __init__(
        self,
        model_path: str | None = None,
        confidence: float | None = None,
        device: str | None = None,
    ) -> None:
        self._model_path = str(model_path or config.YOLO_MODEL_PATH)
        self._conf       = confidence or config.DETECTION_CONF
        self._device     = self._resolve_device(device or config.DEVICE)
        self._model: Optional[YOLO] = None
        self._ambulance_detector = AmbulanceDetector()
        self._load()

    # ──────────────────────────────────────────────────────────────────────────
    # Internals
    # ──────────────────────────────────────────────────────────────────────────

    def _resolve_device(self, device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            if torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def _load(self) -> None:
        logger.info(f"Loading vehicle detector: {self._model_path} on {self._device}")
        self._model = YOLO(self._model_path)
        if config.USE_FP16 and self._device == "cuda":
            self._model.to(self._device, half=True)
            logger.info("YOLO running in FP16 mode.")
        else:
            self._model.to(self._device)
        logger.info("Vehicle detector ready.")

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def track(self, frame: np.ndarray) -> list[TrackedVehicle]:
        """
        Run tracking on a single BGR frame.

        Returns a list of TrackedVehicle objects.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded.")

        results = self._model.track(
            frame,
            conf=self._conf,
            imgsz=config.MODEL_IMG_SIZE,
            half=config.USE_FP16 and self._device == "cuda",
            persist=True,
            tracker="models/custom_tracker.yaml",
            verbose=False,
            device=self._device,
        )

        tracked: list[TrackedVehicle] = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                if box.id is None:
                    continue  # Object not assigned a track ID yet
                
                track_id = int(box.id[0])
                cls_id   = int(box.cls[0])
                cls_name = self._model.names.get(cls_id, "unknown").lower()
                conf     = float(box.conf[0])

                # Keep only vehicle classes (COCO ids or emergency labels)
                is_vehicle  = cls_id in config.VEHICLE_CLASS_IDS
                is_emergency = any(em in cls_name for em in config.EMERGENCY_LABELS)

                if not (is_vehicle or is_emergency):
                    continue

                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                friendly_name = config.VEHICLE_CLASS_IDS.get(cls_id, cls_name)

                tracked.append(
                    TrackedVehicle(
                        track_id=track_id,
                        bbox=(x1, y1, x2, y2),
                        class_name=friendly_name,
                        confidence=conf,
                        is_emergency=is_emergency,
                    )
                )

        self._ambulance_detector.process(frame, tracked)
        return tracked
