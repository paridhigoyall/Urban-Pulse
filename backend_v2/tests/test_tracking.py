import pytest
import numpy as np
from backend_v2.tracking.tracker import CentroidTracker
from backend_v2.tracking.counter import VehicleCounter


def test_centroid_tracker_lifecycle():
    tracker = CentroidTracker(max_disappeared=2, max_distance=50)

    det1 = [{"center": (100, 100), "class": "car", "bbox": (80, 80, 120, 120)}]
    objects = tracker.update(det1)
    assert len(objects) == 1
    assert 0 in objects

    # Frame 2: Move slightly
    det2 = [{"center": (105, 105), "class": "car", "bbox": (85, 85, 125, 125)}]
    objects = tracker.update(det2)
    assert len(objects) == 1
    assert objects[0]["center"] == (105, 105)

    # Frame 3: Disappear
    objects = tracker.update([])
    assert len(objects) == 1

    # Frame 4: Disappear again -> exceed max_disappeared (2)
    objects = tracker.update([])
    assert len(objects) == 0


def test_vehicle_counter():
    counter = VehicleCounter()
    tracked = {
        0: {"class": "car", "center": (100, 100)},
        1: {"class": "bus", "center": (200, 200)}
    }

    summary = counter.update(tracked)
    assert summary["active_vehicles"] == 2
    assert summary["unique_vehicles"] == 2
    assert summary["class_counts"]["car"] == 1
    assert summary["class_counts"]["bus"] == 1
