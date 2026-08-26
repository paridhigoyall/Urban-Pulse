"""
Urban Pulse v2
YOLO Vehicle Detection Module

Responsibilities
----------------
• Load YOLO model once
• Preprocess incoming frame
• Run inference
• Filter vehicle classes
• Return structured detections

Author: Urban Pulse v2
"""

from pathlib import Path
import cv2
import torch
from ultralytics import YOLO

from backend_v2.detection.preprocess import FramePreprocessor
from backend_v2.config import config


class VehicleDetector:

    def __init__(self):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"[Detector] Device : {self.device}")

        model_path = Path(config.MODEL_PATH)

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        self.model = YOLO(str(model_path))

        self.model.to(self.device)

        self.preprocessor = FramePreprocessor()

        self.allowed_classes = set(
            config.CLASSES
        )

    # ----------------------------------------------------------

    def detect(self, frame):

        """
        Returns

        processed_frame

        detections =

        [

            {

                bbox

                class

                confidence

                center

                area

            }

        ]

        """

        processed = self.preprocessor.process(frame)

        results = self.model.predict(

            processed,

            imgsz=config.IMAGE_SIZE,

            conf=config.CONFIDENCE,

            iou=config.IOU,

            verbose=False,

            device=self.device

        )[0]

        detections = []

        for box in results.boxes:

            cls = int(box.cls[0])

            label = self.model.names[cls]

            if label not in self.allowed_classes:
                continue

            conf = float(box.conf[0])

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            w = x2 - x1
            h = y2 - y1

            cx = x1 + w // 2
            cy = y1 + h // 2

            detections.append(

                {

                    "bbox": (x1, y1, x2, y2),

                    "class": label,

                    "confidence": conf,

                    "center": (cx, cy),

                    "width": w,

                    "height": h,

                    "area": w * h

                }

            )

        return processed, detections

    # ----------------------------------------------------------

    @staticmethod
    def count_by_class(detections):

        counts = {}

        for det in detections:

            cls = det["class"]

            counts[cls] = counts.get(cls, 0) + 1

        return counts

    # ----------------------------------------------------------

    @staticmethod
    def total_vehicles(detections):

        return len(detections)


# --------------------------------------------------------------
# Standalone Test
# --------------------------------------------------------------

if __name__ == "__main__":

    detector = VehicleDetector()

    image = cv2.imread("../../samples/test.jpg")

    if image is None:

        print("No sample image found.")

        exit()

    processed, detections = detector.detect(image)

    print()

    print("Vehicles :", len(detections))

    print(detector.count_by_class(detections))

    for det in detections:

        x1, y1, x2, y2 = det["bbox"]

        cv2.rectangle(

            processed,

            (x1, y1),

            (x2, y2),

            (0, 255, 0),

            2,

        )

        cv2.putText(

            processed,

            f'{det["class"]} {det["confidence"]:.2f}',

            (x1, y1 - 5),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (0, 255, 0),

            2,

        )

    cv2.imshow("Detection", processed)

    cv2.waitKey(0)

    cv2.destroyAllWindows()