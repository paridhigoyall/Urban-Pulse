import pytest
from backend_v2.traffic.prediction import TrafficPredictor


def test_traffic_predictor_updates():
    predictor = TrafficPredictor()
    res1 = predictor.update(0.05)
    assert res1["current_density"] == 0.05
    assert res1["method"] == "Current Value"

    res2 = predictor.update(0.10)
    res3 = predictor.update(0.15)
    assert res3["method"] == "Weighted Average"
    assert res3["trend"] == "INCREASING"


def test_traffic_predictor_stats():
    predictor = TrafficPredictor()
    for val in [0.02, 0.05, 0.08, 0.12, 0.15]:
        predictor.update(val)
    stats = predictor.statistics()
    assert stats["minimum"] == 0.02
    assert stats["maximum"] == 0.15
    assert "average" in stats
