"""
emergency/emergency_handler.py
───────────────────────────────
Detects emergency vehicles in a lane's tracked vehicles and triggers
the SignalController override.

Detection sources:
  1. is_emergency flag from VehicleDetector (YOLO class label matching)
  2. Optional: audio siren detection hook (stub for future integration)

State machine:
  NORMAL → EMERGENCY_ACTIVE (when emergency vehicle detected in any lane)
  EMERGENCY_ACTIVE → NORMAL (when vehicle no longer tracked or timeout)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from models.tracked_vehicle import TrackedVehicle
from signal_control.signal_controller import SignalController
from utils.logger import logger
import config


@dataclass
class EmergencyState:
    active: bool = False
    lane_id: int = -1
    vehicle_id: int = -1
    detected_at: float = 0.0
    timeout: float = 30.0   # safety: auto-clear after N seconds


class EmergencyHandler:
    """
    Monitors all lanes for emergency vehicles each frame.
    When detected, calls signal_controller.emergency_override(lane_id).
    """

    def __init__(self, signal_controller: SignalController) -> None:
        self._ctrl  = signal_controller
        self._state = EmergencyState()

    @property
    def is_active(self) -> bool:
        return self._state.active

    @property
    def suppressed_violation_window(self) -> bool:
        """
        Returns True if violations should be suppressed
        (within EMERGENCY_VIOLATION_SUPPRESS seconds of activation).
        """
        if not self._state.active:
            return False
        elapsed = time.monotonic() - self._state.detected_at
        return elapsed < config.EMERGENCY_VIOLATION_SUPPRESS

    def update(self, lane_id: int, tracked: list[TrackedVehicle]) -> None:
        """
        Call every frame per lane with tracked vehicles.
        Handles both activation and auto-clearing.
        """
        now = time.monotonic()

        # Check timeout
        if self._state.active and (now - self._state.detected_at) > self._state.timeout:
            logger.info("Emergency vehicle timeout — clearing override.")
            self._clear()

        # Scan for emergency vehicles in this lane
        emergency_vehicles = [v for v in tracked if v.is_emergency]
        if emergency_vehicles:
            ev = emergency_vehicles[0]
            if not self._state.active or self._state.lane_id != lane_id:
                logger.warning(
                    f"🚑 Emergency vehicle detected | "
                    f"lane={lane_id} | track_id={ev.track_id} | "
                    f"class={ev.class_name}"
                )
                self._state = EmergencyState(
                    active=True,
                    lane_id=lane_id,
                    vehicle_id=ev.track_id,
                    detected_at=now,
                )
                self._ctrl.emergency_override(lane_id)
        else:
            # No emergency vehicle visible in this lane
            if self._state.active and self._state.lane_id == lane_id:
                # Check if the emergency vehicle has left (not tracked anymore)
                active_ids = {v.track_id for v in tracked}
                if self._state.vehicle_id not in active_ids:
                    logger.info(
                        f"Emergency vehicle {self._state.vehicle_id} left lane {lane_id} — clearing override."
                    )
                    self._clear()

    def _clear(self) -> None:
        self._state = EmergencyState()
        self._ctrl.clear_emergency()
