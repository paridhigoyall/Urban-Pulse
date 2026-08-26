import pytest
import numpy as np
from backend_v2.app import UrbanPulse


def test_urban_pulse_pipeline():
    app = UrbanPulse()
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    output = app.process_frame(dummy_frame, fps=30.0)
    assert output is not None
    assert output.shape == (720, 1280, 3)
