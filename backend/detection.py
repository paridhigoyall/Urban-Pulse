"""
Urban Pulse v2
Vehicle Detection Module

Author : Paridhi Goyal
Version : 2.0

Features
--------
✓ YOLOv8 Vehicle Detection
✓ Automatic CPU / CUDA Selection
✓ Night Image Enhancement (CLAHE)
✓ ROI Support
✓ Tracking Ready
✓ Performance Metrics
✓ Clean Detection Objects
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from backend.config import config

# ==========================================================
# Logger
# ==========================================================

logger = logging.getLogger("UrbanPulse.Detector")


# ==========================================================
# COCO Vehicle Classes
# ==========================================================

COCO_VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    1: "bicycle",
}


# ==========================================================
# Vehicle Detector
# ==========================================================

class VehicleDetector:
    """
    YOLOv8 Vehicle Detector

    Returns structured detections ready for

        Density
        Prediction
        Signal Controller
        Dashboard
        Analytics
    """

    def __init__(self):

        logger.info("Initializing Vehicle Detector...")

        self.device = self._select_device()

        logger.info(f"Using device : {self.device}")

        self.model = YOLO(str(config.MODEL_PATH))

        self.model.to(self.device)

        self.confidence = config.CONFIDENCE

        self.iou = config.IOU

        self.image_size = config.IMAGE_SIZE

        self.allowed_classes = COCO_VEHICLE_CLASSES

        self.clahe = cv2.createCLAHE(
            clipLimit=3.0,
            tileGridSize=(8, 8)
        )

        logger.info("YOLO model loaded successfully.")

    # ------------------------------------------------------
    # Device Selection
    # ------------------------------------------------------

    def _select_device(self):

        if config.DEVICE.lower() == "cpu":
            return "cpu"

        if config.DEVICE.lower() == "cuda":

            if torch.cuda.is_available():
                return "cuda"

            logger.warning("CUDA requested but unavailable.")

            return "cpu"

        # Auto

        if torch.cuda.is_available():
            return "cuda"

        if hasattr(torch.backends, "mps"):

            if torch.backends.mps.is_available():
                return "mps"

        return "cpu"
    # ------------------------------------------------------
    # Image Enhancement
    # ------------------------------------------------------

    def _enhance_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Enhance low-light images using adaptive CLAHE.
        """

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

        l, a, b = cv2.split(lab)

        if l.mean() < 100:
            l = self.clahe.apply(l)

        enhanced = cv2.merge((l, a, b))

        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


    # ------------------------------------------------------
    # ROI Mask
    # ------------------------------------------------------

    def _apply_roi(
        self,
        frame: np.ndarray,
        roi_mask: np.ndarray | None
    ) -> np.ndarray:

        if roi_mask is None:
            return frame

        return cv2.bitwise_and(frame, frame, mask=roi_mask)


    # ------------------------------------------------------
    # Vehicle Center
    # ------------------------------------------------------

    @staticmethod
    def _center(box):

        x1, y1, x2, y2 = box

        return (
            int((x1 + x2) / 2),
            int((y1 + y2) / 2),
        )


    # ------------------------------------------------------
    # Bounding Box Area
    # ------------------------------------------------------

    @staticmethod
    def _area(box):

        x1, y1, x2, y2 = box

        return max(0, x2 - x1) * max(0, y2 - y1)


    # ------------------------------------------------------
    # Emergency Vehicle Heuristic
    # ------------------------------------------------------

    def _detect_emergency(
        self,
        class_name: str,
        box,
        frame_shape
    ) -> bool:
        """
        Temporary heuristic.

        Can later be replaced with
        ambulance/firetruck classifier.
        """

        if class_name != "bus":
            return False

        frame_area = frame_shape[0] * frame_shape[1]

        if self._area(box) > frame_area * 0.15:
            return True

        return False


    # ------------------------------------------------------
    # Run YOLO
    # ------------------------------------------------------

    def _infer(self, frame):

        return self.model.predict(

            frame,

            imgsz=self.image_size,

            conf=self.confidence,

            iou=self.iou,

            device=self.device,

            verbose=False,

        )[0]
    # ------------------------------------------------------
    # Image Enhancement
    # ------------------------------------------------------

    def _enhance_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Enhance low-light images using adaptive CLAHE.
        """

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

        l, a, b = cv2.split(lab)

        if l.mean() < 100:
            l = self.clahe.apply(l)

        enhanced = cv2.merge((l, a, b))

        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


    # ------------------------------------------------------
    # ROI Mask
    # ------------------------------------------------------

    def _apply_roi(
        self,
        frame: np.ndarray,
        roi_mask: np.ndarray | None
    ) -> np.ndarray:

        if roi_mask is None:
            return frame

        return cv2.bitwise_and(frame, frame, mask=roi_mask)


    # ------------------------------------------------------
    # Vehicle Center
    # ------------------------------------------------------

    @staticmethod
    def _center(box):

        x1, y1, x2, y2 = box

        return (
            int((x1 + x2) / 2),
            int((y1 + y2) / 2),
        )


    # ------------------------------------------------------
    # Bounding Box Area
    # ------------------------------------------------------

    @staticmethod
    def _area(box):

        x1, y1, x2, y2 = box

        return max(0, x2 - x1) * max(0, y2 - y1)


    # ------------------------------------------------------
    # Emergency Vehicle Heuristic
    # ------------------------------------------------------

    def _detect_emergency(
        self,
        class_name: str,
        box,
        frame_shape
    ) -> bool:
        """
        Temporary heuristic.

        Can later be replaced with
        ambulance/firetruck classifier.
        """

        if class_name != "bus":
            return False

        frame_area = frame_shape[0] * frame_shape[1]

        if self._area(box) > frame_area * 0.15:
            return True

        return False


    # ------------------------------------------------------
    # Run YOLO
    # ------------------------------------------------------

    def _infer(self, frame):

        return self.model.predict(

            frame,

            imgsz=self.image_size,

            conf=self.confidence,

            iou=self.iou,

            device=self.device,

            verbose=False,

        )[0]
    # ------------------------------------------------------
    # Main Detection Pipeline
    # ------------------------------------------------------

    def process(
        self,
        frame: np.ndarray,
        roi_mask: np.ndarray | None = None
    ) -> Dict:
        """
        Process a frame and return structured detection results.

        Returns
        -------
        dict
        """

        start_time = time.perf_counter()

        original = frame.copy()

        # -----------------------------------------------
        # Enhancement
        # -----------------------------------------------

        enhanced = self._enhance_frame(original)

        enhanced = self._apply_roi(
            enhanced,
            roi_mask
        )

        # -----------------------------------------------
        # YOLO Inference
        # -----------------------------------------------

        results = self._infer(enhanced)

        detections = []

        emergency = False

        # -----------------------------------------------
        # Parse Detections
        # -----------------------------------------------

        if results.boxes is not None:

            for box in results.boxes:

                cls_id = int(box.cls[0])

                if cls_id not in self.allowed_classes:
                    continue

                confidence = float(box.conf[0])

                x1, y1, x2, y2 = (
                    box.xyxy[0]
                    .cpu()
                    .numpy()
                    .astype(int)
                )

                bbox = (
                    x1,
                    y1,
                    x2,
                    y2
                )

                area = self._area(bbox)

                # Ignore tiny detections

                if area < 400:
                    continue

                class_name = self.allowed_classes[cls_id]

                center = self._center(bbox)

                emergency = (
                    emergency
                    or
                    self._detect_emergency(
                        class_name,
                        bbox,
                        frame.shape
                    )
                )

                detections.append(

                    {

                        "id": None,

                        "class_id": cls_id,

                        "class_name": class_name,

                        "confidence": round(
                            confidence,
                            3
                        ),

                        "bbox": bbox,

                        "center": center,

                        "area": area,

                    }

                )

        # -----------------------------------------------
        # Performance
        # -----------------------------------------------

        processing_time = time.perf_counter() - start_time

        fps = (
            1 / processing_time
            if processing_time > 0
            else 0
        )

        return {

            "frame": enhanced,

            "detections": detections,

            "vehicle_count": len(detections),

            "processing_time": round(
                processing_time,
                4
            ),

            "fps": round(
                fps,
                2
            ),

            "emergency": emergency,

        }