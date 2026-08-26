"""
Urban Pulse v2
YOLO Fine-Tuning Pipeline

Responsibilities
----------------
• Train / fine-tune YOLOv8 model on traffic dataset
• Support early stopping (patience)
• Save fine-tuned checkpoint to models/

Author: Urban Pulse v2
"""

from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO

from backend_v2.config import config


def train_yolo(
    data_yaml: str = "config/classes.yaml",
    epochs: int = 10,
    img_size: int = 640,
    patience: int = 10,
    device: str = "auto",
):
    """
    Fine-tune YOLOv8n detector on dataset.
    """
    model_path = config.MODEL_PATH
    if not model_path.exists():
        print(f"[Train YOLO] Pre-trained weights not found at {model_path}, downloading yolov8n.pt...")
        model = YOLO("yolov8n.pt")
    else:
        model = YOLO(str(model_path))

    print(f"\n[Train YOLO] Starting training for {epochs} epochs (patience={patience})...")

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        patience=patience,
        device=device if device != "auto" else "",
        project=str(config.MODELS_DIR),
        name="urban_pulse_yolo",
        exist_ok=True,
    )

    print("\n[Train YOLO] Fine-tuning completed!")
    return results


def main():
    parser = argparse.ArgumentParser(description="Urban Pulse v2 YOLO Trainer")
    parser.add_argument("--data", default="config/classes.yaml", help="Path to data YAML")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--device", default="auto", help="Device (cpu, cuda, or auto)")

    args = parser.parse_args()

    train_yolo(
        data_yaml=args.data,
        epochs=args.epochs,
        patience=args.patience,
        device=args.device
    )


if __name__ == "__main__":
    main()
