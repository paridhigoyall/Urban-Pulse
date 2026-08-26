import pytest
import numpy as np
from backend_v2.benchmark.metrics import compute_iou, evaluate_frame_detections, BenchmarkEvaluator
from backend_v2.benchmark.comparison import ModelRunner, get_all_comparison_models


def test_iou_and_eval():
    boxA = (10, 10, 50, 50)
    boxB = (10, 10, 50, 50)
    assert compute_iou(boxA, boxB) == 1.0

    boxC = (100, 100, 150, 150)
    assert compute_iou(boxA, boxC) == 0.0

    preds = [{"bbox": (10, 10, 50, 50)}]
    gts = [{"bbox": (12, 12, 52, 52)}]
    tp, fp, fn = evaluate_frame_detections(preds, gts, iou_threshold=0.5)
    assert tp == 1
    assert fp == 0
    assert fn == 0


def test_benchmark_evaluator():
    evaluator = BenchmarkEvaluator()
    preds = [{"bbox": (10, 10, 50, 50)}]
    gts = [{"bbox": (10, 10, 50, 50)}]
    evaluator.update(preds, gts, latency_ms=12.5)

    summary = evaluator.summary()
    assert summary["f1_score"] == 100.0
    assert summary["avg_latency_ms"] == 12.5


def test_comparison_models():
    models = get_all_comparison_models()
    assert "Urban Pulse (YOLOv8n)" in models
    assert "YOLOv5s" in models

    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    runner = models["YOLOv5s"]
    dets, latency = runner.predict(dummy)
    assert isinstance(dets, list)
    assert latency > 0
