import pytest
import numpy as np
from backend_v2.detection.detector import VehicleDetector


def test_vehicle_detector_init_and_infer():
    detector = VehicleDetector()
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    processed, detections = detector.detect(dummy_frame)
    assert processed is not None
    assert isinstance(detections, list)
    assert processed.shape == (720, 1280, 3)