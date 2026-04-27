"""
signal_control/signal_controller.py
─────────────────────────────────────
Intelligent Traffic Signal Controller

Rules:
  • Base green time = 10 s; max = 40 s
  • For every VEHICLES_PER_STEP vehicles above 0 → add TIME_PER_STEP seconds
  • Only ONE lane is green at a time
  • Round-robin rotation with priority override for high-density lanes
  • After each cycle, the next highest-density lane is chosen;
    lanes that have been waiting > 2 full cycles get priority to avoid starvation
  • Emergency override → target lane instantly green, others red

Signal states:
  GREEN | YELLOW (3 s transition) | RED
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from threading import Lock

import config
from utils.logger import logger


class SignalState(str, Enum):
    GREEN  = "GREEN"
    YELLOW = "YELLOW"
    RED    = "RED"


YELLOW_DURATION = 3.0   # seconds


@dataclass
class LaneSignal:
    lane_id: int
    state: SignalState = SignalState.RED
    green_time: float  = config.BASE_GREEN_TIME
    time_remaining: float = 0.0
    cycles_waited: int    = 0


class SignalController:
    """
    Thread-safe signal controller for NUM_LANES lanes.

    Usage:
        ctrl = SignalController(num_lanes=4)
        # In main loop:
        ctrl.update(vehicle_counts=[5, 12, 3, 8])
        states = ctrl.get_states()
    """

    def __init__(self, num_lanes: int = config.NUM_LANES) -> None:
        self._num_lanes     = num_lanes
        self._lanes         = [LaneSignal(lane_id=i) for i in range(num_lanes)]
        self._lock          = Lock()
        self._active_lane   = 0
        self._phase         = "GREEN"      # GREEN | YELLOW
        self._phase_started = time.monotonic()
        self._emergency_lane: int | None = None
        self._last_counts   = [0] * num_lanes

        # Kick off first lane
        self._activate_lane(0, vehicle_count=0)

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def update(self, vehicle_counts: list[int]) -> None:
        """
        Call this every second (or every frame) with current vehicle counts.
        Drives the state machine forward.

        Args:
            vehicle_counts : list of int, one per lane (current frame count)
        """
        with self._lock:
            self._last_counts = list(vehicle_counts[:self._num_lanes])
            self._tick()

    def emergency_override(self, lane_id: int) -> None:
        """
        Immediately switch the given lane to GREEN (emergency vehicle detected).
        Sets all other lanes to RED.
        """
        with self._lock:
            logger.warning(f"🚨 EMERGENCY override → lane {lane_id}")
            self._emergency_lane  = lane_id
            self._activate_lane(lane_id, vehicle_count=0, duration=config.MAX_GREEN_TIME)

    def clear_emergency(self) -> None:
        with self._lock:
            self._emergency_lane = None
            logger.info("Emergency cleared, resuming normal signal rotation.")

    def get_states(self) -> list[dict]:
        """Return a snapshot of all lane signal states (thread-safe)."""
        with self._lock:
            now = time.monotonic()
            snap = []
            for lane in self._lanes:
                elapsed = now - self._phase_started if lane.lane_id == self._active_lane else 0
                remaining = max(0.0, lane.time_remaining - elapsed)
                snap.append({
                    "lane_id":       lane.lane_id,
                    "state":         lane.state.value,
                    "green_time":    round(lane.green_time, 1),
                    "time_remaining": round(remaining, 1),
                    "cycles_waited": lane.cycles_waited,
                })
            return snap

    @property
    def emergency_lane(self) -> int | None:
        return self._emergency_lane

    # ──────────────────────────────────────────────────────────────────────────
    # Internal state machine
    # ──────────────────────────────────────────────────────────────────────────

    def _tick(self) -> None:
        now     = time.monotonic()
        elapsed = now - self._phase_started
        active  = self._lanes[self._active_lane]

        if self._phase == "GREEN":
            if elapsed >= active.time_remaining:
                # Transition to YELLOW
                self._phase         = "YELLOW"
                self._phase_started = now
                active.state        = SignalState.YELLOW
                logger.debug(f"Lane {self._active_lane} → YELLOW")

        elif self._phase == "YELLOW":
            if elapsed >= YELLOW_DURATION:
                # End of cycle → choose next lane
                active.state = SignalState.RED
                next_lane    = self._choose_next_lane()
                count        = self._last_counts[next_lane]
                self._activate_lane(next_lane, count)
                logger.info(
                    f"Signal cycle: lane {next_lane} → GREEN "
                    f"({count} vehicles, {self._lanes[next_lane].green_time:.0f}s)"
                )

    def _activate_lane(
        self,
        lane_id: int,
        vehicle_count: int,
        duration: float | None = None,
    ) -> None:
        for lane in self._lanes:
            if lane.lane_id == lane_id:
                lane.state         = SignalState.GREEN
                lane.green_time    = duration or self._calc_green_time(vehicle_count)
                lane.time_remaining = lane.green_time
                lane.cycles_waited  = 0
            else:
                lane.state = SignalState.RED
                if lane.lane_id != self._active_lane:
                    lane.cycles_waited += 1

        self._active_lane   = lane_id
        self._phase         = "GREEN"
        self._phase_started = time.monotonic()

    def _choose_next_lane(self) -> int:
        """
        Select the next lane to get green signal.

        Priority:
          1. Emergency override (already handled externally)
          2. Lanes that have waited ≥ 2 full cycles (anti-starvation)
          3. Lane with highest vehicle count
          4. Simple round-robin fallback
        """
        # Anti-starvation: find lanes with longest wait
        max_wait = max(l.cycles_waited for l in self._lanes)
        if max_wait >= 2:
            starved = [l.lane_id for l in self._lanes
                       if l.cycles_waited >= 2 and l.lane_id != self._active_lane]
            if starved:
                # Among starved, pick highest vehicle count
                return max(starved, key=lambda lid: self._last_counts[lid])

        # Pick highest vehicle count (excluding current)
        candidates = [l.lane_id for l in self._lanes if l.lane_id != self._active_lane]
        return max(candidates, key=lambda lid: self._last_counts[lid])

    @staticmethod
    def _calc_green_time(vehicle_count: int) -> float:
        """
        Formula:
            green = BASE + floor(vehicles / VEHICLES_PER_STEP) * TIME_PER_STEP
            Capped at MAX_GREEN_TIME
        """
        steps = vehicle_count // config.VEHICLES_PER_STEP
        t = config.BASE_GREEN_TIME + steps * config.TIME_PER_STEP
        return min(float(t), float(config.MAX_GREEN_TIME))
