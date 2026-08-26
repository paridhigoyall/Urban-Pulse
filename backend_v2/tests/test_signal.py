import pytest
from backend_v2.traffic.signal_controller import SignalController


def test_signal_controller_base():
    controller = SignalController(base_green=15, alpha=120, min_green=8, max_green=90)
    result = controller.evaluate(predicted_density=0.10, congestion_index=0.20)
    assert result["signal"] == "GREEN"
    assert result["traffic_level"] == "LOW"
    assert result["green_time"] > 8


def test_signal_controller_emergency():
    controller = SignalController()
    result = controller.evaluate(predicted_density=0.10, congestion_index=0.20, emergency=True)
    assert result["green_time"] == controller.max_green
    assert result["emergency"] is True


def test_signal_controller_high_congestion():
    controller = SignalController()
    result = controller.evaluate(predicted_density=0.50, congestion_index=0.80)
    assert result["signal"] == "RED"
    assert result["traffic_level"] == "HIGH"
