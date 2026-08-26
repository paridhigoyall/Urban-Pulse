"""
Urban Pulse v2
Main Pipeline

Flow
----
Video / Image
 ↓
Detection
 ↓
Tracking
 ↓
Density
 ↓
Prediction
 ↓
Signal Control
 ↓
Analytics
 ↓
Visualization

Author : Urban Pulse v2
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import cv2

from backend_v2.config import config
from backend_v2.detection.detector import VehicleDetector
from backend_v2.detection.visualization import Visualizer

from backend_v2.tracking.tracker import CentroidTracker
from backend_v2.tracking.counter import VehicleCounter

from backend_v2.traffic.density import DensityCalculator
from backend_v2.traffic.prediction import TrafficPredictor
from backend_v2.traffic.signal_controller import SignalController

from backend_v2.analytics.logger import TrafficLogger
from backend_v2.analytics.statistics import TrafficStatistics
from backend_v2.analytics.heatmap import TrafficHeatmap
from backend_v2.analytics.reports import ReportGenerator
from backend_v2.anpr.plate_detector import PlateDetector


class UrbanPulse:

    def __init__(self):

        print("\nInitializing Urban Pulse v2...\n")

        self.detector = VehicleDetector()
        self.plate_detector = PlateDetector()
        self.visualizer = Visualizer()

        self.tracker = CentroidTracker()
        self.counter = VehicleCounter()

        self.density_engine = DensityCalculator(
            zone_area=getattr(config, "ZONE_AREA", 200.0)
        )

        self.predictor = TrafficPredictor()

        self.signal_controller = SignalController(
            base_green=getattr(config, "BASE_GREEN", 15),
            alpha=getattr(config, "ALPHA", 1.25),
            min_green=getattr(config, "GREEN_MIN", 8),
            max_green=getattr(config, "GREEN_MAX", 90),
        )

        self.logger = TrafficLogger()
        self.statistics = TrafficStatistics()
        self.heatmap = TrafficHeatmap()
        self.report_generator = ReportGenerator()

        print("Urban Pulse v2 Ready\n")

    # --------------------------------------------------

    def process_frame(self, frame, fps):

        processed_frame, detections = self.detector.detect(frame)

        plates = self.plate_detector.detect_multiple(
            processed_frame,
            detections
        )

        tracked = self.tracker.update(detections)
        counter_stats = self.counter.update(tracked)

        density_result = self.density_engine.evaluate(
            detections,
            processed_frame.shape
        )

        prediction_result = self.predictor.update(
            density_result["density"]
        )

        signal_result = self.signal_controller.evaluate(
            predicted_density=prediction_result["predicted_density"],
            congestion_index=density_result["congestion_index"]
        )

        self.statistics.update(
            vehicle_count=density_result["vehicle_count"],
            density=density_result["density"],
            occupancy=density_result["occupancy"],
            fps=fps,
            green_time=signal_result["green_time"],
            predicted_density=prediction_result["predicted_density"],
        )

        self.heatmap.update(
            detections,
            processed_frame.shape
        )

        self.logger.log(
            vehicle_count=density_result["vehicle_count"],
            density=density_result["density"],
            occupancy=density_result["occupancy"],
            traffic_level=density_result["traffic_level"],
            congestion_index=density_result["congestion_index"],
            predicted_density=prediction_result["predicted_density"],
            prediction_method=prediction_result["method"],
            green_time=signal_result["green_time"],
            signal=signal_result["signal"],
            fps=fps,
            plates=[p["plate"] for p in plates if p.get("valid", False)],
        )

        output = self.visualizer.render(
            processed_frame,
            detections,
            plates,
            density_result["vehicle_count"],
            density_result["density"],
            prediction_result["predicted_density"],
            signal_result["green_time"],
            fps,
            signal_result["signal"]
        )

        return output

    # --------------------------------------------------

    def run(self, source, output_path=None, no_display=False):

        str_src = str(source).strip()
        if str_src in ("0", "1", "2"):
            source = int(str_src)

        is_image = False
        if isinstance(source, str):
            src_path = Path(source)
            if src_path.is_file() and src_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]:
                is_image = True

        if is_image:
            frame = cv2.imread(str(source))
            if frame is None:
                raise RuntimeError(f"Unable to load image file: {source}")

            output = self.process_frame(frame, fps=30.0)

            if output_path:
                out_p = Path(output_path)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_p), output)
                print(f"Processed output saved to: {out_p}")

            if not no_display:
                try:
                    cv2.imshow("Urban Pulse v2", output)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                except Exception as e:
                    print(f"[Display Warning] Window display unavailable: {e}")

        else:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video source: {source}")

            writer = None
            if output_path:
                out_p = Path(output_path)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                fps_cap = cap.get(cv2.CAP_PROP_FPS) or 30.0
                w_cap = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
                h_cap = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
                writer = cv2.VideoWriter(str(out_p), fourcc, fps_cap, (w_cap, h_cap))

            prev_time = time.time()

            try:
                while True:
                    success, frame = cap.read()
                    if not success:
                        break

                    current_time = time.time()
                    fps = 1 / max(current_time - prev_time, 0.0001)
                    prev_time = current_time

                    output = self.process_frame(frame, fps)

                    if writer:
                        writer.write(output)

                    if not no_display:
                        try:
                            cv2.imshow("Urban Pulse v2", output)
                            key = cv2.waitKey(1)
                            if key == ord("q"):
                                break
                        except Exception:
                            pass
            finally:
                cap.release()
                if writer:
                    writer.release()
                cv2.destroyAllWindows()

        # Session completion exports & reports
        heatmap_path = self.heatmap.save()
        json_log_path = self.logger.export_json()
        summary_stats = self.statistics.summary()
        report_path = self.report_generator.generate(summary_stats)

        print("\nSession Summary:")
        print("----------------")
        for k, v in summary_stats.items():
            print(f"  {k}: {v}")

        print(f"\nArtifacts:")
        print(f"  Heatmap Saved : {heatmap_path}")
        print(f"  JSON Log Saved: {json_log_path}")
        print(f"  Report Saved  : {report_path}")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(description="Urban Pulse v2 Pipeline Orchestrator")

    parser.add_argument(
        "--source",
        default="0",
        help="Video source (camera index, video file path, or image file path)"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path to save processed image/video"
    )

    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable GUI window display (recommended for headless environments)"
    )

    args = parser.parse_args()

    app = UrbanPulse()

    app.run(
        source=args.source,
        output_path=args.output,
        no_display=args.no_display
    )


if __name__ == "__main__":

    main()