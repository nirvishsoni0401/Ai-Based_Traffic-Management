import cv2
import numpy as np
import pytesseract

from utils.logger import logger
from models.tracked_vehicle import TrackedVehicle

class AmbulanceDetector:
    def __init__(self):
        self._known_ambulances: set[int] = set()
        self._ocr_frame_counter: dict[int, int] = {}
        self._OCR_INTERVAL = 10  # Check OCR every 10 frames per vehicle

    def process(self, frame: np.ndarray, tracked: list[TrackedVehicle]) -> None:
        """
        In-place modification of TrackedVehicle objects if they match heuristic criteria.
        """
        for vehicle in tracked:
            tid = vehicle.track_id
            
            # 1. Check if already confirmed
            if tid in self._known_ambulances:
                vehicle.is_emergency = True
                vehicle.class_name = "ambulance"
                continue
                
            # 2. Filter by YOLO class
            if vehicle.class_name not in ["truck", "bus"]:
                continue
                
            x1, y1, x2, y2 = vehicle.bbox
            
            # Safety bounds
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            vw = x2 - x1
            vh = y2 - y1
            
            if vw < 20 or vh < 20:
                continue

            # 3. Shape Filter
            if not self._is_ambulance_shape(vw, vh):
                continue
                
            roi = frame[y1:y2, x1:x2]
            
            # 4. White Dominance
            if not self._has_white_dominance(roi):
                continue
                
            # 5. Emergency Lights
            if not self._has_emergency_lights(roi):
                continue
                
            # 6. Throttled OCR
            count = self._ocr_frame_counter.get(tid, 0)
            if count % self._OCR_INTERVAL == 0:
                if self._run_ocr(roi):
                    logger.warning(f"🚑 Hybrid heuristics confirmed ambulance! track_id={tid}")
                    self._known_ambulances.add(tid)
                    vehicle.is_emergency = True
                    vehicle.class_name = "ambulance"
            
            self._ocr_frame_counter[tid] = count + 1

    def _is_ambulance_shape(self, w: int, h: int) -> bool:
        ratio = w / float(h)
        # typical van/box shape is 0.8 to 3.0 depending on perspective.
        return 0.7 <= ratio <= 3.0

    def _has_white_dominance(self, roi: np.ndarray) -> bool:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # Define white color range in HSV
        lower_white = np.array([0, 0, 180])
        upper_white = np.array([180, 40, 255])
        mask = cv2.inRange(hsv, lower_white, upper_white)
        white_ratio = cv2.countNonZero(mask) / (roi.shape[0] * roi.shape[1])
        return white_ratio > 0.25  # At least 25% white pixels

    def _has_emergency_lights(self, roi: np.ndarray) -> bool:
        # Check upper 30% of ROI for lights
        h_roi = int(roi.shape[0] * 0.3)
        if h_roi < 5:
            return False
            
        top_roi = roi[:h_roi, :]
        hsv = cv2.cvtColor(top_roi, cv2.COLOR_BGR2HSV)
        
        # Red bounds (wraps around Hue)
        lower_red1 = np.array([0, 120, 100])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 120, 100])
        upper_red2 = np.array([180, 255, 255])
        
        # Blue bounds
        lower_blue = np.array([100, 150, 100])
        upper_blue = np.array([130, 255, 255])
        
        mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
        
        red_count = cv2.countNonZero(mask_red)
        blue_count = cv2.countNonZero(mask_blue)
        
        # We assume either red or blue lights must be present
        return (red_count > 10) or (blue_count > 10)

    def _run_ocr(self, roi: np.ndarray) -> bool:
        # Convert to grayscale and threshold
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # CLAHE for contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        
        try:
            # PSM 11 (Sparse text. Find as much text as possible in no particular order)
            config = "--oem 3 --psm 11 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ "
            text = pytesseract.image_to_string(gray, config=config)
            text = text.upper()
            
            keywords = ["AMBULANCE", "EMS", "EMERGENCY"]
            for kw in keywords:
                if kw in text:
                    return True
            return False
        except Exception as e:
            logger.error(f"Ambulance OCR error: {e}")
            return False
