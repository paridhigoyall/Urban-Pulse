"""
Urban Pulse - Main Pipeline
Chains: Camera → Detection → Density → Prediction → Signal → ANPR → Dashboard log

Run:
    python app.py --source 0              # webcam
    python app.py --source rtsp://...     # IP camera
    python app.py --source sample.mp4     # video file
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import requests

from detection   import VehicleDetector
from density     import calculate_density, IntersectionCoordinator
from prediction  import TrafficPredictor
from signal_logic import MultiPhaseController
from anpr        import ANPRProcessor


# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
ZONE_AREA_M2         = 200.0   # calibrate per intersection
REROUTE_DENSITY_THR  = 25.0
MAPS_API_KEY         = "YOUR_GOOGLE_MAPS_API_KEY"
LOG_CSV              = Path("data/traffic_log.csv")
INTERSECTION_ID      = "INT_01"


def suggest_route(density: float, maps_api_key: str = MAPS_API_KEY) -> str | None:
    """Query Google Maps for an alternate route when density is high."""
    if density < REROUTE_DENSITY_THR:
        return None
    # Stub – replace with real origin/destination from intersection metadata
    try:
        r = requests.get(
            "https://maps.googleapis.com/maps/api/directions/json",
            params={"origin": "auto", "destination": "auto",
                    "alternatives": "true", "key": maps_api_key},
            timeout=2,
        )
        data = r.json()
        if data.get("routes"):
            return data["routes"][0]["summary"]
    except Exception:
        pass
    return None


def log_event(writer, row: dict) -> None:
    writer.writerow(row)


def main(source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    detector   = VehicleDetector()
    predictor  = TrafficPredictor()            # LSTM predictor
    controller = MultiPhaseController(n_phases=4)
    anpr       = ANPRProcessor()
    coordinator = IntersectionCoordinator(
        intersection_ids=[INTERSECTION_ID, "INT_02", "INT_03"]
    )

    LOG_CSV.parent.mkdir(exist_ok=True)
    log_file = open(LOG_CSV, "a", newline="")
    fields   = ["timestamp", "intersection", "vehicle_count",
                 "density", "predicted_density", "green_time",
                 "emergency", "route", "plates"]
    writer   = csv.DictWriter(log_file, fieldnames=fields)
    if LOG_CSV.stat().st_size == 0:
        writer.writeheader()

    frame_id    = 0
    prev_density = 0.0

    print("[Urban Pulse] Pipeline started. Press Q to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Stream ended.")
            break

        # ── Detection ──────────────────────────
        detections, emergency, viz = detector.detect(frame)
        vehicle_count = len(detections)

        # ── Density ────────────────────────────
        density = calculate_density(vehicle_count, ZONE_AREA_M2)

        # ── Prediction ─────────────────────────
        predicted_density = predictor.update(density)

        # ── Signal Logic ───────────────────────
        green_time = controller.calculate_green_time(
            predicted_density, emergency=emergency
        )

        # ── Multi-Intersection Coordination ────
        coordinator.update(INTERSECTION_ID, density, green_time)
        adjusted = coordinator.coordinate()
        green_time = adjusted.get(INTERSECTION_ID, green_time)

        # ── Rerouting ──────────────────────────
        route = suggest_route(density)

        # ── ANPR (every 5th frame to save compute) ──
        plates = []
        if frame_id % 5 == 0:
            for det in detections[:3]:          # process top-3 vehicles
                result = anpr.process(frame, det["bbox"])
                if result:
                    plates.append(result["plate_text"])

        # ── Log ────────────────────────────────
        log_event(writer, {
            "timestamp":        datetime.utcnow().isoformat(),
            "intersection":     INTERSECTION_ID,
            "vehicle_count":    vehicle_count,
            "density":          round(density, 4),
            "predicted_density": round(predicted_density, 4),
            "green_time":       round(green_time, 2),
            "emergency":        emergency,
            "route":            route or "",
            "plates":           "|".join(plates),
        })

        # ── Display ────────────────────────────
        cv2.putText(viz, f"Vehicles: {vehicle_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(viz, f"Density: {density:.2f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(viz, f"Green: {green_time:.1f}s", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
        if emergency:
            cv2.putText(viz, "! EMERGENCY !", (10, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        if route:
            cv2.putText(viz, f"Reroute: {route}", (10, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)

        cv2.imshow("Urban Pulse", viz)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        prev_density = density
        frame_id    += 1

    cap.release()
    log_file.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Urban Pulse Traffic System")
    parser.add_argument("--source", default=0,
                        help="Video source: 0=webcam, path, or RTSP URL")
    args = parser.parse_args()
    main(args.source)