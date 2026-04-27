"""
plate_detection/plate_detector.py
──────────────────────────────────
Custom model (best.pt) based number plate detector.

Pipeline per vehicle crop:
  1. Run best.pt on the cropped vehicle region
  2. Return PlateDetection with bbox *relative to the vehicle crop*
     and a high-quality cropped plate image for OCR
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from ultralytics import YOLO
import cv2

import config
from utils.logger import logger
from utils.frame_utils import crop_region


@dataclass
class PlateDetection:
    bbox_in_crop: tuple[int, int, int, int]   # x1,y1,x2,y2 inside vehicle crop
    bbox_in_frame: tuple[int, int, int, int]  # x1,y1,x2,y2 in original frame
    plate_image: np.ndarray                   # cropped plate BGR
    confidence: float


class PlateDetector:
    """
    Wraps the custom best.pt model for number plate localisation.

    Usage:
        detector = PlateDetector()
        plates = detector.detect(frame, vehicle_bbox)
    """

    def __init__(
        self,
        model_path: str | None = None,
        confidence: float | None = None,
        device: str | None = None,
    ) -> None:
        self._model_path = str(model_path or config.PLATE_MODEL_PATH)
        self._conf       = confidence or config.PLATE_CONF
        self._device     = device or "cpu"   # plate detection is fast on CPU
        self._model: Optional[YOLO] = None
        self._load()

    def _load(self) -> None:
        logger.info(f"Loading plate detector: {self._model_path}")
        self._model = YOLO(self._model_path)
        logger.info("Plate detector ready.")

    def detect(
        self,
        frame: np.ndarray,
        vehicle_bbox: tuple[int, int, int, int],
    ) -> list[PlateDetection]:
        """
        Detect plates inside a vehicle bounding box.

        Args:
            frame        : Full BGR frame.
            vehicle_bbox : (x1, y1, x2, y2) of the vehicle in the full frame.

        Returns:
            List of PlateDetection objects (usually 0 or 1 per vehicle).
        """
        vx1, vy1, vx2, vy2 = vehicle_bbox
        crop = frame[vy1:vy2, vx1:vx2]
        if crop.size == 0:
            return []

        results = self._model(crop, conf=self._conf, verbose=False)
        detections: list[PlateDetection] = []

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                conf = float(box.conf[0])
                px1, py1, px2, py2 = [int(v) for v in box.xyxy[0].tolist()]

                # Clamp to crop size
                ch, cw = crop.shape[:2]
                px1, py1 = max(0, px1), max(0, py1)
                px2, py2 = min(cw, px2), min(ch, py2)

                plate_img = crop[py1:py2, px1:px2]
                if plate_img.size == 0:
                    continue

                # Absolute coords in full frame
                abs_x1 = vx1 + px1
                abs_y1 = vy1 + py1
                abs_x2 = vx1 + px2
                abs_y2 = vy1 + py2

                detections.append(
                    PlateDetection(
                        bbox_in_crop=(px1, py1, px2, py2),
                        bbox_in_frame=(abs_x1, abs_y1, abs_x2, abs_y2),
                        plate_image=plate_img.copy(),
                        confidence=conf,
                    )
                )

        return detections
