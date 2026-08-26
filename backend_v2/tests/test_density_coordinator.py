import pytest
from backend_v2.traffic.density import DensityCalculator
from backend_v2.traffic.coordinator import GreenWaveCoordinator


def test_density_calculator():
    calc = DensityCalculator(zone_area=200.0)
    detections = [{"area": 10000}, {"area": 20000}]
    frame_shape = (720, 1280, 3)

    res = calc.evaluate(detections, frame_shape)
    assert res["vehicle_count"] == 2
    assert res["density"] == 2 / 200.0
    assert res["occupancy"] > 0
    assert res["traffic_level"] in ["LOW", "MEDIUM", "HIGH"]


def test_green_wave_coordinator():
    coordinator = GreenWaveCoordinator()
    coordinator.update_intersection("INT_1", density=0.05, predicted_density=0.10, green_time=20)
    coordinator.update_intersection("INT_2", density=0.25, predicted_density=0.40, green_time=35)

    summary = coordinator.summary()
    assert summary["total_intersections"] == 2
    assert "INT_2" in summary["coordination"]
    assert summary["coordination"]["INT_2"]["priority"] == "HIGH"
    assert summary["coordination"]["INT_1"]["priority"] == "NORMAL"
