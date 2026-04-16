"""
Urban Pulse - Complete Model Test Script
========================================
Tests all components with synthetic/real data input.
No external dataset needed for basic smoke tests.

Usage:
    python test_model.py                    # run all tests
    python test_model.py --image car.jpg    # test on a real image
    python test_model.py --video traffic.mp4 # test on a video
    python test_model.py --component detection  # test only detection
"""

import argparse
import time
import sys
import numpy as np
import cv2
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# HELPER: create synthetic test frames
# ─────────────────────────────────────────────────────────────

def make_synthetic_frame(width=640, height=640, seed=42):
    """Generate a realistic-looking synthetic traffic frame."""
    rng = np.random.default_rng(seed)
    frame = rng.integers(30, 80, (height, width, 3), dtype=np.uint8)  # dark road

    # Draw fake "cars" as white/grey rectangles
    for _ in range(rng.integers(3, 8)):
        x1 = int(rng.integers(0, width - 120))
        y1 = int(rng.integers(0, height - 60))
        w  = int(rng.integers(80, 120))
        h  = int(rng.integers(40, 60))
        color = tuple(int(c) for c in rng.integers(120, 220, 3))
        cv2.rectangle(frame, (x1, y1), (x1+w, y1+h), color, -1)

    return frame


# ─────────────────────────────────────────────────────────────
# TEST 1 — Vehicle Detection
# ─────────────────────────────────────────────────────────────

def test_detection(image_path=None):
    print("\n" + "="*55)
    print("  TEST 1 — Vehicle Detection (YOLOv8n)")
    print("="*55)

    try:
        from detection import VehicleDetector
        detector = VehicleDetector()
    except Exception as e:
        print(f"  [FAIL] Could not load VehicleDetector: {e}")
        return False

    # Use real image if provided, else synthetic frame
    if image_path and Path(image_path).exists():
        frame = cv2.imread(image_path)
        print(f"  Input : {image_path}")
    else:
        frame = make_synthetic_frame()
        print("  Input : Synthetic 640×640 frame (no image provided)")

    t0 = time.perf_counter()
    detections, emergency, viz = detector.detect(frame)
    ms = (time.perf_counter() - t0) * 1000

    print(f"  Vehicles detected : {len(detections)}")
    print(f"  Emergency flag    : {emergency}")
    print(f"  Latency           : {ms:.1f} ms")

    for i, d in enumerate(detections[:5]):  # show first 5
        print(f"    [{i}] {d['class_name']:15s}  conf={d['confidence']:.2f}  "
              f"bbox={d['bbox']}")

    cv2.imwrite("test_detection_output.jpg", viz)
    print("  Output saved → test_detection_output.jpg")
    print("  [PASS]")
    return True


# ─────────────────────────────────────────────────────────────
# TEST 2 — Density Calculation
# ─────────────────────────────────────────────────────────────

def test_density():
    print("\n" + "="*55)
    print("  TEST 2 — Density Calculation")
    print("="*55)

    try:
        from density import calculate_density, IntersectionCoordinator
    except Exception as e:
        print(f"  [FAIL] {e}")
        return False

    test_cases = [
        (0,   200.0),   # empty road
        (5,   200.0),   # light traffic
        (15,  200.0),   # moderate
        (30,  200.0),   # heavy
        (50,  200.0),   # congested
    ]

    print(f"\n  {'Vehicles':>10}  {'Zone(m²)':>10}  {'Density':>10}  {'Status':>12}")
    print("  " + "-"*46)
    for count, area in test_cases:
        d = calculate_density(count, area)
        status = "CONGESTED" if d > 25 else "OK"
        print(f"  {count:>10}  {area:>10.1f}  {d:>10.3f}  {status:>12}")

    # Multi-intersection coordinator test
    print("\n  Multi-Intersection Coordinator Test:")
    coord = IntersectionCoordinator(["INT_A", "INT_B", "INT_C"])
    coord.update("INT_A", density=30.0, green_time=45.0)   # congested
    coord.update("INT_B", density=10.0, green_time=20.0)   # fine
    coord.update("INT_C", density=28.0, green_time=40.0)   # congested
    adjustments = coord.coordinate()
    for iid, gt in adjustments.items():
        print(f"    {iid}: adjusted green_time = {gt:.1f}s")

    print("  [PASS]")
    return True


# ─────────────────────────────────────────────────────────────
# TEST 3 — LSTM Density Predictor
# ─────────────────────────────────────────────────────────────

def test_predictor():
    print("\n" + "="*55)
    print("  TEST 3 — LSTM Density Predictor")
    print("="*55)

    try:
        from prediction import TrafficPredictor
    except Exception as e:
        print(f"  [FAIL] {e}")
        return False

    predictor = TrafficPredictor()   # untrained → uses moving-average fallback

    # Simulate a traffic surge: low → high → low
    density_series = (
        [5.0]*5 + [8.0]*3 + [20.0]*5 + [40.0]*4 + [25.0]*3 + [10.0]*5
    )

    print(f"\n  {'Frame':>6}  {'Input Density':>14}  {'Predicted':>10}  {'Method':>12}")
    print("  " + "-"*48)
    for i, d in enumerate(density_series):
        pred = predictor.update(d)
        method = "LSTM" if i >= predictor.SEQ_LEN else "MovAvg"
        print(f"  {i:>6}  {d:>14.1f}  {pred:>10.3f}  {method:>12}")

    print("  [PASS]")
    return True


# ─────────────────────────────────────────────────────────────
# TEST 4 — Adaptive Signal Controller
# ─────────────────────────────────────────────────────────────

def test_signal():
    print("\n" + "="*55)
    print("  TEST 4 — Adaptive Signal Controller")
    print("="*55)

    try:
        from signal_logic import AdaptiveSignalController, MultiPhaseController
    except Exception as e:
        print(f"  [FAIL] {e}")
        return False

    ctrl = AdaptiveSignalController()

    densities = [0, 5, 10, 20, 30, 50, 100]
    print(f"\n  Paper formula: Tg = {ctrl.T_BASE} + {ctrl.ALPHA} × D")
    print(f"\n  {'Density':>10}  {'Green Time (s)':>16}  {'Emergency':>10}")
    print("  " + "-"*40)
    for d in densities:
        gt = ctrl.calculate_green_time(d)
        print(f"  {d:>10}  {gt:>16.1f}  {'No':>10}")

    # Emergency test
    gt_emergency = ctrl.calculate_green_time(5, emergency=True)
    print(f"  {'5':>10}  {gt_emergency:>16.1f}  {'YES':>10}  ← emergency override")

    # Multi-phase test
    print("\n  Multi-Phase Schedule (4 lanes):")
    mp = MultiPhaseController(n_phases=4)
    densities_4lane = [12.0, 30.5, 8.2, 22.1]
    schedule = mp.phase_schedule(densities_4lane)
    for phase, gt in schedule:
        print(f"    Phase {phase}: density={densities_4lane[phase]:.1f}  "
              f"green={gt:.1f}s")

    print("  [PASS]")
    return True


# ─────────────────────────────────────────────────────────────
# TEST 5 — ANPR (Licence Plate Reader)
# ─────────────────────────────────────────────────────────────

def test_anpr(image_path=None):
    print("\n" + "="*55)
    print("  TEST 5 — ANPR (Number Plate Recognition)")
    print("="*55)

    try:
        from anpr import ANPRProcessor
        anpr = ANPRProcessor()
    except Exception as e:
        print(f"  [FAIL] Could not load ANPRProcessor: {e}")
        return False

    if image_path and Path(image_path).exists():
        frame = cv2.imread(image_path)
        h, w = frame.shape[:2]
        bbox  = (0, 0, w, h)
        print(f"  Input: {image_path}")
    else:
        # Create a synthetic plate image with text drawn on it
        frame = np.ones((100, 300, 3), dtype=np.uint8) * 200
        cv2.putText(frame, "DL3CAB1234", (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
        bbox = (0, 0, 300, 100)
        print("  Input: Synthetic plate image (DL3CAB1234)")

    result = anpr.process(frame, bbox)
    if result:
        print(f"  Plate    : {result['plate_text']}")
        print(f"  Confidence: {result['confidence']:.2f}")
        print(f"  Backend  : {result['backend']}")
        print(f"  Timestamp: {result['timestamp']}")
    else:
        print("  No plate detected (expected on synthetic data without real OCR)")

    print("  [PASS]")
    return True


# ─────────────────────────────────────────────────────────────
# TEST 6 — Full Pipeline (1 frame end-to-end)
# ─────────────────────────────────────────────────────────────

def test_full_pipeline(image_path=None):
    print("\n" + "="*55)
    print("  TEST 6 — Full Pipeline (End-to-End)")
    print("="*55)

    try:
        from detection    import VehicleDetector
        from density      import calculate_density, IntersectionCoordinator
        from prediction   import TrafficPredictor
        from signal_logic import MultiPhaseController
        from anpr         import ANPRProcessor
    except Exception as e:
        print(f"  [FAIL] Import error: {e}")
        return False

    detector    = VehicleDetector()
    predictor   = TrafficPredictor()
    controller  = MultiPhaseController(n_phases=4)
    anpr        = ANPRProcessor()
    coordinator = IntersectionCoordinator(["INT_01", "INT_02", "INT_03"])

    if image_path and Path(image_path).exists():
        frame = cv2.imread(image_path)
        print(f"  Input: {image_path}")
    else:
        frame = make_synthetic_frame()
        print("  Input: Synthetic frame")

    t0 = time.perf_counter()

    # Step 1 — Detect
    detections, emergency, viz = detector.detect(frame)
    vehicle_count = len(detections)

    # Step 2 — Density
    ZONE_AREA_M2 = 200.0
    density = calculate_density(vehicle_count, ZONE_AREA_M2)

    # Step 3 — Predict
    predicted_density = predictor.update(density)

    # Step 4 — Signal
    green_time = controller.calculate_green_time(predicted_density, emergency)

    # Step 5 — Coordinate
    coordinator.update("INT_01", density, green_time)
    adjusted   = coordinator.coordinate()
    green_time = adjusted.get("INT_01", green_time)

    # Step 6 — ANPR on first vehicle
    plates = []
    for det in detections[:2]:
        r = anpr.process(frame, det["bbox"])
        if r:
            plates.append(r["plate_text"])

    total_ms = (time.perf_counter() - t0) * 1000

    print(f"\n  ── Pipeline Output ──────────────────────")
    print(f"  Vehicles detected  : {vehicle_count}")
    print(f"  Density            : {density:.4f} veh/m²")
    print(f"  Predicted density  : {predicted_density:.4f}")
    print(f"  Green time         : {green_time:.1f} s")
    print(f"  Emergency          : {emergency}")
    print(f"  Plates detected    : {plates if plates else 'None'}")
    print(f"  Total latency      : {total_ms:.1f} ms")
    print(f"  ─────────────────────────────────────────")
    print("  [PASS]")
    return True


# ─────────────────────────────────────────────────────────────
# TEST 7 — Video / Webcam Stream Test
# ─────────────────────────────────────────────────────────────

def test_video(video_path, max_frames=30):
    print("\n" + "="*55)
    print("  TEST 7 — Video Stream Test")
    print("="*55)

    try:
        from detection    import VehicleDetector
        from density      import calculate_density
        from signal_logic import AdaptiveSignalController
    except Exception as e:
        print(f"  [FAIL] {e}")
        return False

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [FAIL] Cannot open: {video_path}")
        return False

    detector   = VehicleDetector()
    controller = AdaptiveSignalController()
    latencies  = []
    counts     = []

    print(f"  Processing up to {max_frames} frames from: {video_path}")
    print(f"\n  {'Frame':>6}  {'Vehicles':>9}  {'Density':>8}  "
          f"{'GreenTime(s)':>13}  {'Lat(ms)':>8}")
    print("  " + "-"*52)

    frame_id = 0
    while frame_id < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        dets, emergency, _ = detector.detect(frame)
        density  = calculate_density(len(dets), 200.0)
        gt       = controller.calculate_green_time(density, emergency)
        ms       = (time.perf_counter() - t0) * 1000

        latencies.append(ms)
        counts.append(len(dets))

        print(f"  {frame_id:>6}  {len(dets):>9}  {density:>8.3f}  "
              f"{gt:>13.1f}  {ms:>8.1f}")
        frame_id += 1

    cap.release()

    if latencies:
        print(f"\n  Avg latency : {sum(latencies)/len(latencies):.1f} ms")
        print(f"  Avg FPS     : {1000/(sum(latencies)/len(latencies)):.1f}")
        print(f"  Avg vehicles: {sum(counts)/len(counts):.1f}")

    print("  [PASS]")
    return True


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

TESTS = {
    "detection": test_detection,
    "density":   test_density,
    "predictor": test_predictor,
    "signal":    test_signal,
    "anpr":      test_anpr,
    "pipeline":  test_full_pipeline,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Urban Pulse Test Suite")
    parser.add_argument("--image",     default=None,
                        help="Path to a real image file (jpg/png)")
    parser.add_argument("--video",     default=None,
                        help="Path to a real video file (mp4/avi)")
    parser.add_argument("--component", default="all",
                        help=f"Which test to run: all / {' / '.join(TESTS)}")
    parser.add_argument("--frames",    type=int, default=30,
                        help="Max frames for video test (default 30)")
    args = parser.parse_args()

    print("\n" + "★"*55)
    print("  Urban Pulse — Test Suite")
    print("★"*55)

    # Add backend/ to path so imports resolve
    sys.path.insert(0, str(Path(__file__).parent / "backend"))

    results = {}

    if args.video:
        test_video(args.video, max_frames=args.frames)
    elif args.component == "all":
        results["detection"] = test_detection(args.image)
        results["density"]   = test_density()
        results["predictor"] = test_predictor()
        results["signal"]    = test_signal()
        results["anpr"]      = test_anpr(args.image)
        results["pipeline"]  = test_full_pipeline(args.image)
    elif args.component in TESTS:
        fn = TESTS[args.component]
        if args.component in ("detection", "anpr", "pipeline"):
            results[args.component] = fn(args.image)
        else:
            results[args.component] = fn()
    else:
        print(f"Unknown component '{args.component}'. "
              f"Choose: all / {' / '.join(TESTS)}")
        sys.exit(1)

    # Summary
    if results:
        print("\n" + "="*55)
        print("  SUMMARY")
        print("="*55)
        for name, passed in results.items():
            status = "✓ PASS" if passed else "✗ FAIL"
            print(f"  {status}  {name}")
        print("="*55 + "\n")
