"""
utils/frame_utils.py — Common image/frame helpers.
"""
from __future__ import annotations
import cv2
import numpy as np
import base64


def resize_frame(frame: np.ndarray, width: int = 640) -> np.ndarray:
    """Resize keeping aspect ratio."""
    h, w = frame.shape[:2]
    scale = width / w
    return cv2.resize(frame, (width, int(h * scale)), interpolation=cv2.INTER_LINEAR)


def frame_to_base64(frame: np.ndarray, quality: int = 70) -> str:
    """Encode BGR frame to JPEG base64 string for WebSocket streaming."""
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def crop_region(frame: np.ndarray, bbox: tuple[int, int, int, int],
                pad: int = 5) -> np.ndarray:
    """Crop a bounding-box region with optional padding."""
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    return frame[y1:y2, x1:x2]


def draw_bbox(frame: np.ndarray, bbox: tuple, label: str = "",
              color: tuple = (0, 255, 0), thickness: int = 2) -> np.ndarray:
    """Draw a single bounding box with label."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return frame


def draw_counting_line(frame: np.ndarray, y: int,
                       color: tuple = (0, 0, 255)) -> np.ndarray:
    """Draw a horizontal vehicle counting line."""
    h, w = frame.shape[:2]
    cv2.line(frame, (0, y), (w, y), color, 2)
    return frame


def overlay_text(frame: np.ndarray, lines: list[str],
                 origin: tuple = (10, 30), scale: float = 0.6,
                 color: tuple = (0, 255, 255)) -> np.ndarray:
    """Write multiple lines of HUD text onto a frame."""
    x, y = origin
    for line in lines:
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 2, cv2.LINE_AA)
        y += int(scale * 40)
    return frame
