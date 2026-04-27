from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional, Any

import cv2
import numpy as np

import config
from detection.vehicle_detector import VehicleDetector
from models.tracked_vehicle import TrackedVehicle
from plate_detection.plate_detector import PlateDetector
from ocr.plate_ocr import PlateOCR
from counting.vehicle_counter import VehicleCounter, CountState
from violation.violation_detector import ViolationDetector, ViolationEvent
from emergency.emergency_handler import EmergencyHandler
from signal_control.signal_controller import SignalController, SignalState
from utils.frame_utils import (
    draw_bbox, draw_counting_line, overlay_text, frame_to_base64, resize_frame
)
from utils.logger import logger

@dataclass
class FrameResult:
    lane_id: int
    frame_b64: str
    count: int
    signal_state: str
    tracked: list[dict] = field(default_factory=list)
    plates: dict[int, str] = field(default_factory=dict)
    violations: list[dict] = field(default_factory=list)
    fps: float = 0.0
    emergency: bool = False

@dataclass
class ProcessResult:
    frame: np.ndarray
    tracked: list[TrackedVehicle]
    count_state: CountState
    line_y: int
    my_signal_state: SignalState
    violations: list[Any]
    fps: float

class LanePipeline:
    def __init__(
        self,
        lane_id: int,
        source: str | int,
        signal_controller: SignalController,
        emergency_handler: EmergencyHandler,
        violation_queue: queue.Queue,
    ) -> None:
        self.lane_id           = lane_id
        self._source           = source
        self._signal_ctrl      = signal_controller
        self._emergency        = emergency_handler
        self._violation_queue  = violation_queue

        self._vehicle_detector: Optional[VehicleDetector] = None
        self._plate_detector:   Optional[PlateDetector]   = None
        self._ocr:              Optional[PlateOCR]        = None
        self._counter:          Optional[VehicleCounter]  = None
        self._violation_det:    Optional[ViolationDetector] = None

        self._state_lock = threading.Lock()
        self._latest_result: Optional[FrameResult] = None

        self._stop_event   = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None
        self._process_thread: Optional[threading.Thread] = None
        self._viz_thread: Optional[threading.Thread] = None

        self._frame_queue = queue.Queue(maxsize=config.QUEUE_SIZE_FRAMES)
        self._viz_queue = queue.Queue(maxsize=config.QUEUE_SIZE_VIZ)

        self._plate_cache: dict[int, str] = {}
        self._fps_deque: list[float] = []

        self._ocr_executor = ThreadPoolExecutor(max_workers=config.OCR_WORKERS, thread_name_prefix=f"ocr-{self.lane_id}")
        self._pending_ocr: set[int] = set()
        self._cache_lock = threading.Lock()
        
    def start(self) -> None:
        self._init_components()
        self._reader_thread = threading.Thread(target=self._reader_loop, name=f"lane-{self.lane_id}-read", daemon=True)
        self._process_thread = threading.Thread(target=self._process_loop, name=f"lane-{self.lane_id}-proc", daemon=True)
        self._viz_thread = threading.Thread(target=self._viz_loop, name=f"lane-{self.lane_id}-viz", daemon=True)
        
        self._reader_thread.start()
        self._process_thread.start()
        self._viz_thread.start()
        logger.info(f"Lane {self.lane_id} pipeline started (3-stage)")

    def stop(self) -> None:
        self._stop_event.set()
        # Empty queues to unblock threads
        try:
            while not self._frame_queue.empty(): self._frame_queue.get_nowait()
            while not self._viz_queue.empty(): self._viz_queue.get_nowait()
        except queue.Empty:
            pass
            
        if self._reader_thread: self._reader_thread.join(timeout=2)
        if self._process_thread: self._process_thread.join(timeout=2)
        if self._viz_thread: self._viz_thread.join(timeout=2)
        self._ocr_executor.shutdown(wait=False)

    def get_state(self) -> Optional[FrameResult]:
        with self._state_lock:
            return self._latest_result

    def _init_components(self) -> None:
        self._vehicle_detector = VehicleDetector()
        self._plate_detector   = PlateDetector()
        self._ocr              = PlateOCR()
        self._counter          = VehicleCounter(self.lane_id)
        self._violation_det    = ViolationDetector(self.lane_id)

    def _reader_loop(self) -> None:
        cap = cv2.VideoCapture(self._source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        frame_idx = 0
        target_fps = getattr(config, 'TARGET_FPS', 30)
        frame_time = 1.0 / target_fps if target_fps > 0 else 0
        
        while not self._stop_event.is_set():
            t_start = time.time()
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
                
            frame_idx += 1
            # We resize early to reduce memory overhead in queues
            frame = resize_frame(frame, width=config.MODEL_IMG_SIZE)
            
            # Put in queue, dropping oldest if full to avoid latency buildup
            try:
                self._frame_queue.put_nowait(frame)
            except queue.Full:
                try:
                    self._frame_queue.get_nowait()
                    self._frame_queue.put_nowait(frame)
                except (queue.Empty, queue.Full):
                    pass
            
            elapsed = time.time() - t_start
            sleep_time = frame_time - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
                
        cap.release()

    def _process_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame = self._frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue
                
            t0 = time.monotonic()
            h, w = frame.shape[:2]

            # ---------------- TRACKING ----------------
            tracked = self._vehicle_detector.track(frame)

            # ---------------- EMERGENCY ----------------
            self._emergency.update(self.lane_id, tracked)

            # ---------------- COUNT ----------------
            count_state: CountState = self._counter.update(tracked, h)
            line_y = self._counter.get_line_y(h)

            # ---------------- OCR ----------------
            with self._cache_lock:
                plates_dict = dict(self._plate_cache)
                
            for vehicle in tracked:
                tid = vehicle.track_id
                if tid not in plates_dict and tid not in self._pending_ocr:
                    self._pending_ocr.add(tid)
                    self._ocr_executor.submit(self._run_ocr_async, tid, frame.copy(), vehicle.bbox)

            # ---------------- VIOLATIONS ----------------
            signal_states = self._signal_ctrl.get_states()
            my_signal_state = SignalState(signal_states[self.lane_id]["state"])

            violations = self._violation_det.detect(
                tracked,
                my_signal_state,
                frame,
                line_y,
                plates_dict,
                emergency_active=self._emergency.suppressed_violation_window,
            )

            for v in violations:
                self._violation_queue.put(v)

            fps = self._compute_fps(time.monotonic() - t0)
            
            proc_res = ProcessResult(
                frame=frame,
                tracked=tracked,
                count_state=count_state,
                line_y=line_y,
                my_signal_state=my_signal_state,
                violations=violations,
                fps=fps
            )
            
            try:
                self._viz_queue.put_nowait(proc_res)
            except queue.Full:
                try:
                    self._viz_queue.get_nowait()
                    self._viz_queue.put_nowait(proc_res)
                except (queue.Empty, queue.Full):
                    pass

    def _viz_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                proc_res: ProcessResult = self._viz_queue.get(timeout=1.0)
            except queue.Empty:
                continue
                
            with self._cache_lock:
                plates_dict = dict(self._plate_cache)
                
            display = proc_res.frame.copy()
            b64 = ""
            
            if getattr(config, 'ENABLE_VISUALIZATION', True):
                display = self._annotate(
                    display, 
                    proc_res.tracked, 
                    proc_res.my_signal_state,
                    proc_res.count_state.total, 
                    proc_res.line_y, 
                    plates_dict
                )
                b64 = frame_to_base64(display)

            result = FrameResult(
                lane_id=self.lane_id,
                frame_b64=b64,
                count=proc_res.count_state.total,
                signal_state=proc_res.my_signal_state.value,
                tracked=[{
                    "id": v.track_id,
                    "class": v.class_name,
                    "bbox": v.bbox,
                    "plate": plates_dict.get(v.track_id, ""),
                } for v in proc_res.tracked],
                plates=plates_dict,
                violations=[{
                    "vehicle_id": vv.vehicle_id,
                    "plate": vv.number_plate,
                    "timestamp": vv.timestamp,
                    "image_path": vv.image_path,
                } for vv in proc_res.violations],
                emergency=self._emergency.is_active,
                fps=proc_res.fps
            )

            with self._state_lock:
                self._latest_result = result


    def _run_ocr_async(self, track_id: int, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> None:
        try:
            plates = self._plate_detector.detect(frame, bbox)
            plate_text = ""
            for p in plates:
                ocr_result = self._ocr.read(p.plate_image)
                if ocr_result.text:
                    plate_text = ocr_result.text
                    break
            
            with self._cache_lock:
                if plate_text:
                    self._plate_cache[track_id] = plate_text
                self._pending_ocr.discard(track_id)
        except Exception as e:
            logger.error(f"OCR async task failed for lane {self.lane_id}: {e}")
            with self._cache_lock:
                self._pending_ocr.discard(track_id)

    def _annotate(self, frame, tracked, signal_state, count, line_y, plates_dict):
        signal_colour = {
            SignalState.GREEN:  (0, 220, 0),
            SignalState.YELLOW: (0, 220, 220),
            SignalState.RED:    (0, 0, 220),
        }.get(signal_state, (128, 128, 128))

        draw_counting_line(frame, line_y, color=(0, 0, 255))

        cv2.rectangle(frame, (0, 0), (160, 50), signal_colour, -1)
        cv2.putText(frame, f"{signal_state.value}",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        for vehicle in tracked:
            colour = (0, 165, 255) if vehicle.is_emergency else signal_colour
            label = f"ID:{vehicle.track_id} {vehicle.class_name}"
            plate = plates_dict.get(vehicle.track_id, "")
            if plate:
                label += f" [{plate}]"
            draw_bbox(frame, vehicle.bbox, label, colour)

        overlay_text(frame, [
            f"Lane {self.lane_id}",
            f"Count: {count}",
            f"Tracked: {len(tracked)}",
        ], origin=(10, 75))

        return frame

    def _compute_fps(self, elapsed: float) -> float:
        self._fps_deque.append(elapsed)
        if len(self._fps_deque) > 30:
            self._fps_deque.pop(0)
        avg = sum(self._fps_deque) / len(self._fps_deque)
        return round(1.0 / avg, 1) if avg > 0 else 0.0