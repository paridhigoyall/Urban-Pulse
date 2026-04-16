"""
Urban Pulse - Improved ANPR Module
Paper shortcoming: "recognition accuracy drops from 89% in daylight to 74% at night,
and steep camera angles make plate extraction unreliable."

Fixes applied
-------------
1. Adaptive CLAHE + Gamma correction before OCR.
2. Perspective de-warping for angled plates.
3. Morphological sharpening pipeline.
4. Confidence gating: reject low-confidence reads instead of logging garbage.
5. Optional EasyOCR backend (better accuracy than Tesseract on skewed plates).
"""

import re
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Try EasyOCR first; fall back to pytesseract
try:
    import easyocr
    _READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    _BACKEND = "easyocr"
except ImportError:
    _READER  = None
    _BACKEND = "tesseract"
    try:
        import pytesseract
    except ImportError:
        pytesseract = None
        logger.warning("Neither easyocr nor pytesseract found. ANPR disabled.")


class ANPRProcessor:
    """
    Licence-plate extraction and OCR with night-mode robustness.

    Usage
    -----
    anpr = ANPRProcessor()
    result = anpr.process(frame, vehicle_bbox)
    # → {"plate_text": "DL3CAB1234", "confidence": 0.91, "timestamp": …}
    """

    PLATE_PATTERN = re.compile(
        r"[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}"   # Indian format
        r"|[A-Z0-9]{2,3}[-\s]?[0-9]{3,4}[-\s]?[A-Z]{0,3}"  # generic
    )
    MIN_CONFIDENCE = 0.60

    def __init__(self, log_dir: str = "anpr_logs"):
        self.log_dir  = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self._clahe   = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))

    # ── public ────────────────────────────────
    def process(self, frame: np.ndarray,
                vehicle_bbox: tuple) -> dict | None:
        """
        Extract and read the licence plate within a vehicle bounding box.

        Parameters
        ----------
        frame        : full BGR frame
        vehicle_bbox : (x1, y1, x2, y2)

        Returns
        -------
        dict or None
        """
        roi = self._crop_roi(frame, vehicle_bbox)
        if roi is None:
            return None

        plate_img = self._detect_plate_region(roi)
        if plate_img is None:
            plate_img = roi                           # fallback: use whole ROI

        enhanced  = self._enhance(plate_img)
        text, conf = self._run_ocr(enhanced)

        if conf < self.MIN_CONFIDENCE or not text:
            return None

        clean = self._clean_text(text)
        if not clean:
            return None

        record = {
            "plate_text": clean,
            "confidence": round(conf, 3),
            "timestamp":  datetime.utcnow().isoformat(),
            "backend":    _BACKEND,
        }
        logger.info(f"[ANPR] {clean}  conf={conf:.2f}")
        return record

    # ── internals ─────────────────────────────
    @staticmethod
    def _crop_roi(frame: np.ndarray,
                  bbox: tuple,
                  expand: float = 0.05) -> np.ndarray | None:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        # expand slightly to capture plate below bumper
        pad_y = int((y2 - y1) * expand)
        y2    = min(h, y2 + pad_y)
        roi   = frame[y1:y2, x1:x2]
        return roi if roi.size > 0 else None

    def _detect_plate_region(self, roi: np.ndarray) -> np.ndarray | None:
        """
        Coarse plate localisation via contour analysis.
        Returns None if no plausible plate rectangle found.
        """
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.bilateralFilter(gray, 11, 17, 17)
        edged = cv2.Canny(blur, 30, 200)
        cnts, _ = cv2.findContours(edged, cv2.RETR_TREE,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:10]

        for c in cnts:
            peri  = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.018 * peri, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                aspect = w / h
                if 2.0 < aspect < 6.0:           # typical plate ratio
                    plate = roi[y:y+h, x:x+w]
                    # Perspective de-warp
                    return self._dewarp(plate, approx)
        return None

    @staticmethod
    def _dewarp(roi: np.ndarray,
                corners: np.ndarray) -> np.ndarray:
        """Apply perspective transform to straighten angled plates."""
        pts  = corners.reshape(4, 2).astype(np.float32)
        rect = np.zeros((4, 2), dtype=np.float32)
        s    = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff    = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]

        (tl, tr, br, bl) = rect
        W = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        H = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        if W < 1 or H < 1:
            return roi

        dst = np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]], dtype=np.float32)
        M   = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(roi, M, (W, H))

    def _enhance(self, img: np.ndarray) -> np.ndarray:
        """Multi-step enhancement pipeline for low-light plates."""
        # 1. Upscale (2×) for small plates
        h, w = img.shape[:2]
        img = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

        # 2. Grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) \
               if len(img.shape) == 3 else img

        # 3. Gamma correction for dark frames
        mean_v = gray.mean()
        if mean_v < 80:
            gamma = 1.8
            lut   = np.array([((i / 255.0) ** (1.0 / gamma)) * 255
                               for i in range(256)], dtype=np.uint8)
            gray  = cv2.LUT(gray, lut)

        # 4. CLAHE
        gray = self._clahe.apply(gray)

        # 5. Morphological sharpening
        kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
        gray   = cv2.filter2D(gray, -1, kernel)

        # 6. Binarise
        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    @staticmethod
    def _run_ocr(img: np.ndarray) -> tuple[str, float]:
        """Returns (text, confidence)."""
        if _BACKEND == "easyocr" and _READER:
            results = _READER.readtext(img, detail=1)
            if not results:
                return "", 0.0
            best = max(results, key=lambda r: r[2])
            return best[1].upper(), float(best[2])
        elif pytesseract:
            import pytesseract as tess
            data = tess.image_to_data(img, output_type=tess.Output.DICT,
                                      config="--psm 8 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
            confs  = [c for c in data["conf"] if c != -1]
            texts  = [t for t in data["text"] if t.strip()]
            if not texts:
                return "", 0.0
            conf = float(np.mean(confs)) / 100.0
            return " ".join(texts).upper(), conf
        return "", 0.0

    @staticmethod
    def _clean_text(raw: str) -> str:
        cleaned = re.sub(r"[^A-Z0-9]", "", raw.upper())
        return cleaned if len(cleaned) >= 4 else ""