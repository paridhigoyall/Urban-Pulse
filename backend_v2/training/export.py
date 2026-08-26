"""
Urban Pulse v2
Model Exporter (ONNX / Edge Deployment)

Responsibilities
----------------
• Export fine-tuned YOLOv8 model to ONNX format
• Export LSTM density predictor to ONNX format

Author: Urban Pulse v2
"""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

from backend_v2.config import config
from backend_v2.training.train_lstm import TrafficLSTM


def export_yolo_to_onnx(model_path=None):
    if model_path is None:
        model_path = config.MODEL_PATH

    print(f"\n[Export] Loading YOLO model from {model_path}...")
    model = YOLO(str(model_path))

    exported_path = model.export(format="onnx", imgsz=config.IMAGE_SIZE)
    print(f"[Export] YOLO ONNX Export successful: {exported_path}")
    return exported_path


def export_lstm_to_onnx(model_path=None):
    if model_path is None:
        model_path = config.MODELS_DIR / "traffic_lstm.pt"

    print(f"\n[Export] Loading LSTM model from {model_path}...")
    model = TrafficLSTM(input_dim=1, hidden_dim=64, num_layers=2, output_dim=1)

    if Path(model_path).exists():
        model.load_state_dict(torch.load(model_path, map_location="cpu"))

    model.eval()
    dummy_input = torch.randn(1, 15, 1)
    output_onnx = config.MODELS_DIR / "traffic_lstm.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        str(output_onnx),
        input_names=["seq_input"],
        output_names=["predicted_density"],
        dynamic_axes={"seq_input": {0: "batch_size"}},
        opset_version=14,
        dynamo=False,
    )

    print(f"[Export] LSTM ONNX Export successful: {output_onnx}")
    return str(output_onnx)


def main():
    parser = argparse.ArgumentParser(description="Urban Pulse v2 Model Exporter")
    parser.add_argument("--format", default="onnx", choices=["onnx"], help="Export format")
    args = parser.parse_args()

    try:
        export_yolo_to_onnx()
    except Exception as e:
        print(f"[Export Warning] Could not export YOLO model: {e}")

    try:
        export_lstm_to_onnx()
    except Exception as e:
        print(f"[Export Warning] Could not export LSTM model: {e}")


if __name__ == "__main__":
    main()
