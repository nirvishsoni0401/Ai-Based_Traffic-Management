"""
counting/vehicle_counter.py
────────────────────────────
Line-crossing vehicle counter.

One VehicleCounter per lane.

Algorithm:
  • A horizontal counting line sits at count_line_y (default: 60% frame height)
  • Each tracked vehicle's centroid is recorded every frame
  • When a centroid crosses the line (previous frame above, current below, or vice
    versa), the vehicle is counted
  • Track IDs that have already been counted are stored in a set to prevent
    double-counting if the vehicle lingers on the line

Returns:
  count_total   — cumulative vehicles counted since start
  count_up      — vehicles moving upward
  count_down    — vehicles moving downward
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from models.tracked_vehicle import TrackedVehicle


@dataclass
class CountState:
    total: int = 0
    up: int = 0
    down: int = 0
    counted_ids: set[int] = field(default_factory=set)


class VehicleCounter:
    """
    Stateful counter for a single lane.

    Args:
        lane_id        : 0-based lane index (for logging/state keys)
        line_y_ratio   : Counting line position as fraction of frame height (0–1)
    """

    def __init__(self, lane_id: int, line_y_ratio: float = 0.60) -> None:
        self.lane_id       = lane_id
        self.line_y_ratio  = line_y_ratio
        self._state        = CountState()
        self._prev_cy: dict[int, int] = {}   # track_id → previous centroid y
        self._line_y: Optional[int] = None   # computed on first update

    # ──────────────────────────────────────────────────────────────────────────

    @property
    def total(self) -> int:
        return self._state.total

    @property
    def state(self) -> CountState:
        return self._state

    def get_line_y(self, frame_height: int) -> int:
        if self._line_y is None:
            self._line_y = int(frame_height * self.line_y_ratio)
        return self._line_y

    def update(
        self,
        tracked: list[TrackedVehicle],
        frame_height: int,
    ) -> CountState:
        """
        Call once per frame with the current tracked vehicles.
        Returns the latest CountState.
        """
        line_y = self.get_line_y(frame_height)

        for vehicle in tracked:
            tid = vehicle.track_id
            cy  = vehicle.centroid[1]   # y coordinate of centroid

            prev_cy = self._prev_cy.get(tid)
            if prev_cy is not None and tid not in self._state.counted_ids:
                # Exact line crossing check
                crossed_down = (prev_cy < line_y and cy >= line_y)
                crossed_up   = (prev_cy > line_y and cy <= line_y)
                
                if crossed_down:
                    self._state.total += 1
                    self._state.down += 1
                    self._state.counted_ids.add(tid)
                elif crossed_up:
                    self._state.total += 1
                    self._state.up += 1
                    self._state.counted_ids.add(tid)

            self._prev_cy[tid] = cy

        # Clean up stale track IDs (not seen this frame)
        active_ids = {v.track_id for v in tracked}
        stale = [tid for tid in self._prev_cy if tid not in active_ids]
        for tid in stale:
            del self._prev_cy[tid]

        return self._state

    def reset(self) -> None:
        """Reset counters (e.g., start of a new signal cycle)."""
        self._state = CountState()
        self._prev_cy.clear()
        self._line_y = None
