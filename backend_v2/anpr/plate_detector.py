"""
Urban Pulse v2
License Plate Detection

Responsibilities
----------------
• Extract vehicle ROI
• Detect probable plate region
• Enhance plate image
• OCR integration
• Return structured plate information

Author : Urban Pulse v2
"""

from __future__ import annotations

import cv2
import numpy as np

from backend_v2.anpr.ocr import OCREngine


class PlateDetector:

    def __init__(self):

        self.ocr = OCREngine()

        # Typical Indian plate aspect ratio
        self.min_aspect = 2.0
        self.max_aspect = 6.5

        self.min_width = 60
        self.min_height = 15

    # --------------------------------------------------

    @staticmethod
    def preprocess(plate):

        gray = cv2.cvtColor(
            plate,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.bilateralFilter(
            gray,
            11,
            17,
            17
        )

        gray = cv2.equalizeHist(gray)

        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            5,
        )

        return binary

    # --------------------------------------------------

    def detect_plate(self, frame, vehicle_bbox):

        """
        Parameters
        ----------
        frame : original image

        vehicle_bbox :
            (x1,y1,x2,y2)

        Returns
        -------
        dict
        """

        x1, y1, x2, y2 = vehicle_bbox
        h_frame, w_frame = frame.shape[:2]
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w_frame, int(x2)), min(h_frame, int(y2))

        vehicle = frame[y1:y2, x1:x2]

        if vehicle.size == 0:
            return None

        gray = cv2.cvtColor(
            vehicle,
            cv2.COLOR_BGR2GRAY
        )

        edges = cv2.Canny(
            gray,
            100,
            200
        )

        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        best = None

        largest = 0

        for cnt in contours:

            x, y, w, h = cv2.boundingRect(cnt)

            area = w * h

            aspect = w / max(h, 1)

            if area < largest:
                continue

            if w < self.min_width:
                continue

            if h < self.min_height:
                continue

            if aspect < self.min_aspect:
                continue

            if aspect > self.max_aspect:
                continue

            largest = area

            best = (x, y, w, h)

        if best is None:
            return None

        x, y, w, h = best

        plate = vehicle[
            y:y+h,
            x:x+w
        ]

        processed = self.preprocess(
            plate
        )

        result = self.ocr.recognize(
            processed
        )

        return {

            "bbox": (

                x1 + x,

                y1 + y,

                x1 + x + w,

                y1 + y + h

            ),

            "plate_image": plate,

            "processed_plate": processed,

            "plate": result["plate"],

            "confidence": result["confidence"],

            "valid": result["valid"]

        }

    # --------------------------------------------------

    def detect_multiple(
        self,
        frame,
        detections,
    ):

        results = []

        for det in detections:

            plate = self.detect_plate(

                frame,

                det["bbox"]

            )

            if plate is not None:

                results.append(
                    plate
                )

        return results


# --------------------------------------------------
# Test
# --------------------------------------------------

if __name__ == "__main__":

    import cv2

    image = cv2.imread(
        "../../samples/test.jpg"
    )

    if image is None:

        print("Sample image missing.")

        exit()

    detector = PlateDetector()

    vehicle = (

        200,
        180,
        700,
        500

    )

    result = detector.detect_plate(

        image,

        vehicle

    )

    print(result)