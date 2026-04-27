"""
violation/violation_detector.py
────────────────────────────────
Red-light violation detector.

Logic:
  • Signal states are provided by SignalController
  • A vehicle is in VIOLATION if:
      – Its lane signal is RED
      – Its centroid crosses the counting line (line-crossing event)
      – Emergency override is NOT active (violations suppressed for N seconds)
  • On violation:
      – Snapshot the full frame
      – Trigger OCR on any detected plate
      – Return a ViolationEvent for MongoDB storage

ViolationEvent is forwarded to the database module.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

import config
from signal_control.signal_controller import SignalState
from models.tracked_vehicle import TrackedVehicle
from utils.logger import logger


@dataclass
class ViolationEvent:
    vehicle_id: int
    number_plate: str
    timestamp: float
    lane_id: int
    violation_type: str            # "red_light"
    image_path: str
    image_b64: str = ""            # base64 for DB storage
    confidence: float = 0.0


class ViolationDetector:
    """
    Per-lane violation detector.
    Call detect() on every frame for each lane.
    """

    def __init__(self, lane_id: int) -> None:
        self.lane_id = lane_id
        self._recently_violated: dict[int, float] = {}   # track_id → timestamp
        self._cooldown = 5.0   # seconds before same vehicle can re-trigger
        self._prev_cy: dict[int, int] = {}

    def detect(
        self,
        tracked: list[TrackedVehicle],
        signal_state: SignalState,
        frame: np.ndarray,
        line_y: int,
        plate_texts: dict[int, str],          # track_id → plate text
        emergency_active: bool = False,
    ) -> list[ViolationEvent]:
        """
        Detect red-light violations on a single frame.

        Args:
            tracked        : list of tracked vehicles this frame
            signal_state   : current signal state for this lane
            frame          : full BGR frame (for evidence capture)
            line_y         : y-coordinate of the counting line
            plate_texts    : mapping of track_id to OCR plate text
            emergency_active : suppresses violation logging

        Returns:
            List of new ViolationEvents (may be empty).
        """
        events: list[ViolationEvent] = []

        if signal_state != SignalState.RED or emergency_active:
            # No violations during GREEN/YELLOW or emergency
            self._prev_cy.clear()
            return events

        now = time.time()

        for vehicle in tracked:
            tid = vehicle.track_id
            cy  = vehicle.centroid[1]
            prev_cy = self._prev_cy.get(tid)

            if prev_cy is not None:
                crossed_line = (
                    (prev_cy < line_y <= cy) or   # downward crossing
                    (prev_cy > line_y >= cy)        # upward crossing
                )
                last_time = self._recently_violated.get(tid, 0.0)
                if crossed_line and (now - last_time) > self._cooldown:
                    logger.warning(
                        f"🚨 RED-LIGHT VIOLATION | lane={self.lane_id} | "
                        f"vehicle_id={tid} | plate={plate_texts.get(tid, 'UNKNOWN')}"
                    )
                    img_path = self._save_evidence(frame, tid)
                    from utils.frame_utils import frame_to_base64
                    b64 = frame_to_base64(frame, quality=85)
                    events.append(
                        ViolationEvent(
                            vehicle_id=tid,
                            number_plate=plate_texts.get(tid, "UNKNOWN"),
                            timestamp=now,
                            lane_id=self.lane_id,
                            violation_type="red_light",
                            image_path=str(img_path),
                            image_b64=b64,
                            confidence=vehicle.confidence,
                        )
                    )
                    self._recently_violated[tid] = now

            self._prev_cy[tid] = cy

        # Prune old entries
        active_ids = {v.track_id for v in tracked}
        stale = [tid for tid in self._prev_cy if tid not in active_ids]
        for tid in stale:
            del self._prev_cy[tid]

        return events

    def _save_evidence(self, frame: np.ndarray, vehicle_id: int) -> Path:
        ts = int(time.time())
        filename = f"violation_lane{self.lane_id}_vid{vehicle_id}_{ts}.jpg"
        path = config.CAPTURES_DIR / filename
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return path
