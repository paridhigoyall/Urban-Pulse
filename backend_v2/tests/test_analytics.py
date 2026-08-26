import pytest
from pathlib import Path
from backend_v2.analytics.logger import TrafficLogger
from backend_v2.analytics.statistics import TrafficStatistics
from backend_v2.analytics.heatmap import TrafficHeatmap
from backend_v2.analytics.reports import ReportGenerator


def test_analytics_components(tmp_path):
    # Test TrafficStatistics
    stats = TrafficStatistics()
    stats.update(vehicle_count=5, density=0.05, occupancy=10.0, fps=30.0, green_time=20.0, predicted_density=0.06)
    summary = stats.summary()
    assert summary["peak_vehicle_count"] == 5
    assert summary["average_density"] == 0.05

    # Test TrafficLogger
    logger = TrafficLogger(log_dir=tmp_path / "logs")
    logger.log(
        vehicle_count=5, density=0.05, occupancy=10.0, traffic_level="LOW",
        congestion_index=0.1, predicted_density=0.06, prediction_method="Weighted Average",
        green_time=20.0, signal="GREEN", fps=30.0, plates=["DL3CAB1234"]
    )
    json_path = logger.export_json()
    assert Path(json_path).exists()

    # Test ReportGenerator
    report_gen = ReportGenerator(output_dir=tmp_path / "reports")
    report_path = report_gen.generate(summary)
    assert Path(report_path).exists()

    # Test TrafficHeatmap
    heatmap = TrafficHeatmap()
    heatmap.output_dir = tmp_path / "heatmaps"
    heatmap.update([{"center": (100, 100)}], (480, 640, 3))
    heat_file = heatmap.save()
    assert Path(heat_file).exists()
