"""
ocr/plate_ocr.py
─────────────────
Tesseract OCR pipeline for number plate text extraction.

Preprocessing steps applied before OCR:
  1. Upscale  → ensures characters are large enough for Tesseract
  2. Grayscale
  3. CLAHE    → local contrast enhancement (better than global)
  4. Gaussian blur → reduce sensor noise
  5. Adaptive threshold → binarise under varying lighting
  6. Morphological closing → fill small gaps in strokes
  7. Deskew   → straighten slightly tilted plates

Tesseract is configured with:
  --oem 3   (LSTM + legacy engine)
  --psm 8   (treat as a single word → good for plates)
  Character whitelist: A-Z 0-9 space hyphen

Post-processing:
  • Strip non-alphanumeric characters
  • Minimum length check (≥4 chars)
  • Confidence threshold
"""
from __future__ import annotations

import re
import numpy as np
import cv2
import pytesseract
from dataclasses import dataclass


@dataclass
class OCRResult:
    text: str
    confidence: float   # 0.0–1.0 (Tesseract returns 0-100)
    raw_text: str


_WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- "
_TESSERACT_CONFIG = (
    f"--oem 3 --psm 8 "
    f"-c tessedit_char_whitelist='{_WHITELIST}'"
)
_MIN_CHARS = 4
_MIN_CONFIDENCE = 40.0   # Tesseract confidence 0-100


class PlateOCR:
    """
    Stateless class; all methods are effectively static.
    Instantiate once and reuse across threads (pytesseract is thread-safe).
    """

    # ──────────────────────────────────────────────────────────────────────────
    # Preprocessing
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _upscale(img: np.ndarray, target_height: int = 64) -> np.ndarray:
        h, w = img.shape[:2]
        if h < target_height:
            scale = target_height / h
            img = cv2.resize(img, (int(w * scale), target_height),
                             interpolation=cv2.INTER_CUBIC)
        return img

    @staticmethod
    def _to_gray(img: np.ndarray) -> np.ndarray:
        if len(img.shape) == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

    @staticmethod
    def _clahe(gray: np.ndarray) -> np.ndarray:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        return clahe.apply(gray)

    @staticmethod
    def _denoise(gray: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(gray, (3, 3), 0)

    @staticmethod
    def _threshold(gray: np.ndarray) -> np.ndarray:
        return cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11, 2,
        )

    @staticmethod
    def _morph(binary: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    @staticmethod
    def _deskew(binary: np.ndarray) -> np.ndarray:
        """Correct small rotation using minAreaRect on non-zero pixels."""
        coords = np.column_stack(np.where(binary > 0))
        if len(coords) < 5:
            return binary
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = 90 + angle
        if abs(angle) < 0.5:
            return binary
        (h, w) = binary.shape
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(binary, M, (w, h),
                              flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)

    def preprocess(self, plate_img: np.ndarray) -> np.ndarray:
        img = self._upscale(plate_img)
        img = self._to_gray(img)
        img = self._clahe(img)
        img = self._denoise(img)
        img = self._threshold(img)
        img = self._morph(img)
        img = self._deskew(img)
        return img

    # ──────────────────────────────────────────────────────────────────────────
    # OCR
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _clean(text: str) -> str:
        text = text.upper().strip()
        text = re.sub(r"[^A-Z0-9\- ]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def read(self, plate_img: np.ndarray) -> OCRResult:
        """
        Full OCR pipeline on a raw plate crop.

        Returns OCRResult; text is empty string if extraction failed.
        """
        processed = self.preprocess(plate_img)

        try:
            data = pytesseract.image_to_data(
                processed,
                config=_TESSERACT_CONFIG,
                output_type=pytesseract.Output.DICT,
            )
        except pytesseract.TesseractNotFoundError:
            raise EnvironmentError(
                "Tesseract not found. Install with: sudo apt install tesseract-ocr"
            )

        texts, confs = [], []
        for text, conf in zip(data["text"], data["conf"]):
            try:
                c = float(conf)
            except (ValueError, TypeError):
                c = -1.0
            if c >= _MIN_CONFIDENCE and text.strip():
                texts.append(text.strip())
                confs.append(c)

        raw = " ".join(texts)
        cleaned = self._clean(raw)
        avg_conf = (sum(confs) / len(confs) / 100.0) if confs else 0.0

        if len(cleaned) < _MIN_CHARS:
            cleaned = ""
            avg_conf = 0.0

        return OCRResult(text=cleaned, confidence=avg_conf, raw_text=raw)
