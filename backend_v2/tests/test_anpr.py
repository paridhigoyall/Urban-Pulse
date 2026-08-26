import pytest
import numpy as np
from backend_v2.anpr.postprocess import PlatePostProcessor
from backend_v2.anpr.plate_detector import PlateDetector


def test_plate_postprocessor():
    processor = PlatePostProcessor()

    valid_res = processor.process("DL3CAB1234")
    assert valid_res["valid"] is True
    assert valid_res["plate"] == "DL3CAB1234"

    # Test correction of OCR mistakes (e.g. 'O' -> '0' at end)
    corrected_res = processor.process("MH12DE123O")
    assert corrected_res["plate"] == "MH12DE1230"
    assert corrected_res["valid"] is True

    invalid_res = processor.process("INVALID123")
    assert invalid_res["valid"] is False


def test_plate_detector_clipping():
    detector = PlateDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Out of bounds bbox coordinates
    out_of_bounds_bbox = (-10, -20, 700, 500)
    result = detector.detect_plate(frame, out_of_bounds_bbox)
    # Should safely return None or plate dict without crashing
    assert result is None or isinstance(result, dict)
