"""
Urban Pulse - Benchmark Script
================================
Runs all five models (Urban Pulse + 4 comparison) on a test video /
image folder and prints a comparison table matching Table I / Fig. 1-2
from the paper.

Usage
-----
    python benchmark.py --source citycam_test/   # folder of images
    python benchmark.py --source test.mp4        # video
    python benchmark.py --demo                   # synthetic frames demo

Output
------
  results/benchmark_YYYYMMDD_HHMMSS.csv
  results/benchmark_YYYYMMDD_HHMMSS.json
  Console table (similar to paper Fig. 1 & 2)
"""

import argparse
import json
import time
import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

# Urban Pulse model
from ultralytics import YOLO

# Comparison models
from comparison_models import get_model, COCO_VEHICLE_IDS


# ──────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────
def compute_iou(boxA, boxB) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


def evaluate_frame(predictions, ground_truths,
                   iou_thr: float = 0.5) -> dict:
    """Per-frame TP/FP/FN computation."""
    tp = fp = fn = 0
    matched = set()

    for pred in predictions:
        best_iou = 0.0
        best_idx = -1
        for j, gt in enumerate(ground_truths):
            if j in matched:
                continue
            if pred["class_id"] != gt["class_id"]:
                continue
            iou = compute_iou(pred["bbox"], gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_idx = j
        if best_iou >= iou_thr:
            tp += 1
            matched.add(best_idx)
        else:
            fp += 1

    fn = len(ground_truths) - len(matched)
    return {"tp": tp, "fp": fp, "fn": fn}


def aggregate_metrics(records: list) -> dict:
    """Compute precision, recall, F1 from list of per-frame dicts."""
    TP = sum(r["tp"] for r in records)
    FP = sum(r["fp"] for r in records)
    FN = sum(r["fn"] for r in records)

    precision = TP / (TP + FP + 1e-9)
    recall    = TP / (TP + FN + 1e-9)
    f1        = 2 * precision * recall / (precision + recall + 1e-9)
    accuracy  = TP / (TP + FP + FN + 1e-9)
    return {
        "accuracy":  round(accuracy  * 100, 2),
        "precision": round(precision * 100, 2),
        "recall":    round(recall    * 100, 2),
        "f1":        round(f1        * 100, 2),
    }


# ──────────────────────────────────────────────
# Frame source helpers
# ──────────────────────────────────────────────
def load_frames(source: str, max_frames: int = 500) -> list:
    frames = []
    p = Path(source)

    if p.is_dir():
        for img_path in sorted(p.glob("*.jpg"))[:max_frames]:
            img = cv2.imread(str(img_path))
            if img is not None:
                frames.append(img)
        for img_path in sorted(p.glob("*.png"))[:max_frames - len(frames)]:
            img = cv2.imread(str(img_path))
            if img is not None:
                frames.append(img)
    elif p.suffix in {".mp4", ".avi", ".mov", ".mkv"}:
        cap = cv2.VideoCapture(str(p))
        while len(frames) < max_frames:
            ret, f = cap.read()
            if not ret:
                break
            frames.append(f)
        cap.release()
    else:
        raise ValueError(f"Unsupported source: {source}")

    return frames


def synthetic_frames(n: int = 100) -> list:
    """Generate random BGR frames for a quick smoke-test."""
    np.random.seed(42)
    return [np.random.randint(0, 256, (640, 640, 3), dtype=np.uint8)
            for _ in range(n)]


# ──────────────────────────────────────────────
# Urban Pulse wrapper (YOLOv8n)
# ──────────────────────────────────────────────
class UrbanPulseDetector:
    name = "Urban Pulse (YOLOv8n)"

    def __init__(self, model_path: str = "yolov8n.pt",
                 device: str = "cpu"):
        self.model  = YOLO(model_path)
        self.device = device

    def detect(self, frame: np.ndarray) -> tuple[list, float]:
        t0 = time.perf_counter()
        results = self.model.predict(
            frame, conf=0.40, iou=0.45, imgsz=640, verbose=False
        )[0]
        ms = (time.perf_counter() - t0) * 1000

        dets = []
        for box in results.boxes:
            cid  = int(box.cls[0])
            if cid not in COCO_VEHICLE_IDS:
                continue
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            dets.append({
                "bbox":       tuple(xyxy),
                "class_id":   cid,
                "class_name": COCO_VEHICLE_IDS[cid],
                "confidence": float(box.conf[0]),
            })
        return dets, ms


# ──────────────────────────────────────────────
# Benchmark runner
# ──────────────────────────────────────────────
def run_benchmark(frames: list,
                  ground_truths: list | None = None,
                  device: str = "cpu") -> list:
    """
    Evaluate all five models.

    Parameters
    ----------
    frames        : list of BGR numpy arrays
    ground_truths : list of per-frame GT dicts (optional; skip metrics if None)
    device        : "cpu" or "cuda"

    Returns
    -------
    results : list of per-model result dicts
    """
    models = [
        UrbanPulseDetector(device=device),
        get_model("yolov5s",      device=device),
        get_model("efficientdet", device=device),
        get_model("fasterrcnn",   device=device),
        get_model("ssd",          device=device),
    ]

    results = []
    for model in models:
        print(f"\n  Benchmarking {model.name} …")
        latencies = []
        all_records = []

        for i, frame in enumerate(frames):
            dets, ms = model.detect(frame)
            latencies.append(ms)

            if ground_truths:
                rec = evaluate_frame(dets, ground_truths[i])
                all_records.append(rec)

            if (i + 1) % 50 == 0:
                print(f"    {i+1}/{len(frames)} frames, "
                      f"avg latency = {sum(latencies)/len(latencies):.1f} ms")

        avg_ms = sum(latencies) / len(latencies)
        fps    = 1000 / avg_ms

        entry = {
            "model":      model.name,
            "avg_ms":     round(avg_ms, 2),
            "fps":        round(fps, 1),
        }
        if all_records:
            entry.update(aggregate_metrics(all_records))
        results.append(entry)

    return results


# ──────────────────────────────────────────────
# Pretty-print table
# ──────────────────────────────────────────────
def print_table(results: list) -> None:
    has_metrics = "accuracy" in results[0]
    cols = ["model", "avg_ms", "fps"]
    if has_metrics:
        cols += ["accuracy", "precision", "recall", "f1"]
    widths = [30, 10, 8, 10, 11, 8, 8]

    header = (f"{'Model':<30} {'Latency ms':>10} {'FPS':>8}"
              + ("   Acc%    Prec%   Rec%    F1%" if has_metrics else ""))
    sep    = "─" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for r in results:
        row = (f"{r['model']:<30} {r['avg_ms']:>10.1f} {r['fps']:>8.1f}")
        if has_metrics:
            row += (f"   {r['accuracy']:>5.1f}  {r['precision']:>5.1f}"
                    f"  {r['recall']:>5.1f}  {r['f1']:>5.1f}")
        print(row)
    print(sep)


def save_results(results: list, out_dir: str = "results") -> None:
    Path(out_dir).mkdir(exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = Path(out_dir) / f"benchmark_{ts}"

    # CSV
    with open(f"{base}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # JSON
    with open(f"{base}.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  Results saved → {base}.csv / .json")


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Urban Pulse Benchmark - All 5 Models"
    )
    parser.add_argument("--source",  default=None,
                        help="Image folder or video path")
    parser.add_argument("--demo",    action="store_true",
                        help="Use synthetic frames (no real data needed)")
    parser.add_argument("--frames",  type=int, default=100,
                        help="Max frames to process")
    parser.add_argument("--device",  default="cpu",
                        help="'cpu' or 'cuda'")
    args = parser.parse_args()

    print("=" * 60)
    print("  Urban Pulse — Model Comparison Benchmark")
    print("=" * 60)

    if args.demo:
        print("\n  [DEMO] Using synthetic frames …")
        frames = synthetic_frames(args.frames)
        gt     = None
    elif args.source:
        print(f"\n  Loading frames from: {args.source}")
        frames = load_frames(args.source, max_frames=args.frames)
        gt     = None    # set to your parsed annotations for full metrics
        print(f"  Loaded {len(frames)} frames.")
    else:
        parser.error("Provide --source or --demo")

    results = run_benchmark(frames, ground_truths=gt, device=args.device)
    print_table(results)
    save_results(results)
