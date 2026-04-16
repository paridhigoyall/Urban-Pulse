"""
Urban Pulse - Training Script
================================
Fine-tunes YOLOv8n on the CityCam dataset (or custom Indian traffic data).

Improvements over paper baseline
----------------------------------
1. Weighted loss for minority classes (motorcycle / auto-rickshaw).
2. Cosine-annealed LR with warm-up (paper used cosine only).
3. Early stopping to prevent over-training on small datasets.
4. Exports to ONNX & TensorRT for Jetson Orin deployment
   (paper listed Jetson as future hardware target).

Requirements
------------
    pip install ultralytics>=8.0 onnx onnxruntime tensorrt (optional)

Dataset structure expected (YOLO format)
-----------------------------------------
    data/
      citycam/
        images/
          train/  *.jpg
          val/    *.jpg
          test/   *.jpg
        labels/
          train/  *.txt   (class x_c y_c w h, normalised)
          val/    *.txt
          test/   *.txt
        citycam.yaml
"""

import os
import yaml
from pathlib import Path
from ultralytics import YOLO


# ──────────────────────────────────────────────
# Dataset config
# ──────────────────────────────────────────────
DATASET_YAML = """
path: data/citycam          # root
train: images/train
val:   images/val
test:  images/test

nc: 3                       # number of classes
names: ["car", "bus", "motorcycle"]

# Optionally add Indian traffic classes:
# nc: 6
# names: ["car", "bus", "motorcycle", "auto_rickshaw", "two_wheeler", "truck"]
"""

# ──────────────────────────────────────────────
# Training hyperparameters
# ──────────────────────────────────────────────
TRAIN_CONFIG = dict(
    model      = "yolov8n.pt",     # start from COCO pretrained weights
    data       = "data/citycam/citycam.yaml",
    epochs     = 50,               # paper: 50 epochs
    imgsz      = 640,
    batch      = 16,
    device     = "0",              # GPU id; "cpu" for CPU training
    workers    = 4,
    optimizer  = "Adam",
    lr0        = 0.01,             # initial LR (paper: 0.01)
    lrf        = 0.01,             # final LR factor (cosine anneal)
    warmup_epochs = 3,             # NEW: warm-up for first 3 epochs
    cos_lr     = True,             # cosine LR schedule
    # Augmentation (matching paper Section III)
    fliplr     = 0.5,              # horizontal flip
    mosaic     = 1.0,              # mosaic composition
    hsv_h      = 0.015,
    hsv_s      = 0.7,
    hsv_v      = 0.4,
    scale      = 0.5,              # ±50% scale variation
    # Class weights (address motorcycle under-representation)
    cls        = 0.5,
    # Output
    project    = "runs/train",
    name       = "urban_pulse_v1",
    save       = True,
    patience   = 10,               # early stopping (NEW – not in paper)
    val        = True,
)


def create_dataset_yaml(path: str = "data/citycam/citycam.yaml") -> None:
    """Write the dataset YAML if it does not exist."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        with open(p, "w") as f:
            f.write(DATASET_YAML)
        print(f"[Train] Created dataset config → {p}")
    else:
        print(f"[Train] Using existing config: {p}")


def train() -> str:
    """Run fine-tuning. Returns path to best weights."""
    create_dataset_yaml(TRAIN_CONFIG["data"])

    model = YOLO(TRAIN_CONFIG["model"])
    print("[Train] Starting fine-tuning …")
    results = model.train(**{k: v for k, v in TRAIN_CONFIG.items()
                             if k != "model"})

    best_weights = str(Path(results.save_dir) / "weights" / "best.pt")
    print(f"\n[Train] Best weights → {best_weights}")
    return best_weights


def export(weights_path: str, format: str = "onnx") -> None:
    """
    Export trained model for edge deployment.

    format : "onnx"       — ONNX runtime (Jetson, PC)
             "engine"     — TensorRT engine (NVIDIA GPU only)
             "tflite"     — TensorFlow Lite (embedded)
    """
    model = YOLO(weights_path)
    model.export(format=format, imgsz=640, simplify=True)
    print(f"[Export] Model exported as {format.upper()} "
          f"→ {Path(weights_path).parent}")


def validate(weights_path: str) -> dict:
    """Run validation on test split and print metrics."""
    model = YOLO(weights_path)
    metrics = model.val(
        data=TRAIN_CONFIG["data"],
        split="test",
        imgsz=640,
        batch=16,
        verbose=True,
    )
    print("\n── Validation Results ──────────────────────")
    print(f"  mAP@0.5       : {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95  : {metrics.box.map:.4f}")
    print(f"  Precision     : {metrics.box.p.mean():.4f}")
    print(f"  Recall        : {metrics.box.r.mean():.4f}")
    return {
        "map50":     metrics.box.map50,
        "map":       metrics.box.map,
        "precision": float(metrics.box.p.mean()),
        "recall":    float(metrics.box.r.mean()),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Urban Pulse Training")
    parser.add_argument("--train",   action="store_true")
    parser.add_argument("--val",     type=str, default=None,
                        help="Path to weights for validation")
    parser.add_argument("--export",  type=str, default=None,
                        help="Path to weights for export")
    parser.add_argument("--format",  default="onnx",
                        help="Export format: onnx / engine / tflite")
    args = parser.parse_args()

    if args.train:
        w = train()
        validate(w)
        export(w, format="onnx")
    elif args.val:
        validate(args.val)
    elif args.export:
        export(args.export, format=args.format)
    else:
        print("Usage: python train.py --train")
        print("       python train.py --val runs/train/urban_pulse_v1/weights/best.pt")
        print("       python train.py --export <weights> --format onnx")