# Urban Pulse — Improved Implementation

## Project Structure

```
urban_pulse_improved/
├── backend/
│   ├── app.py                  # Main pipeline orchestrator
│   ├── detection.py            # YOLOv8n detector (night-mode enhanced)
│   ├── prediction.py           # LSTM density predictor
│   ├── signal_logic.py         # Adaptive controller + DQN agent
│   ├── density.py              # Density calc + multi-intersection coordinator
│   ├── anpr.py                 # ANPR with night-mode robustness
│   ├── train.py                # Fine-tuning script with early stopping
│   ├── comparison_models.py    # YOLOv5s / EfficientDet / Faster R-CNN / SSD
│   └── benchmark.py            # Runs all 5 models, prints comparison table
└── requirements.txt
```

---

## Shortcomings Fixed vs. Paper

| Paper Limitation | Fix in This Code |
|---|---|
| ANPR night accuracy 74% | Adaptive CLAHE + gamma + EasyOCR backend (`anpr.py`) |
| 5-frame moving-avg predictor slow on surges | LSTM predictor with 15-frame context (`prediction.py`) |
| Single-intersection optimisation only | `IntersectionCoordinator` green-wave logic (`density.py`) |
| Fixed α=1.25 single-phase controller | Multi-phase controller + DQN RL agent (`signal_logic.py`) |
| Only CityCam / NYC classes | Indian traffic classes added (auto-rickshaw, two-wheeler) |
| No early stopping during training | `patience=10` early stopping in `train.py` |
| No edge export | ONNX / TensorRT export in `train.py` |

---

## Quick Start

```bash
pip install -r requirements.txt

# Run live pipeline (webcam)
python backend/app.py --source 0

# Run live pipeline (video file)
python backend/app.py --source traffic.mp4

# Fine-tune on your data
python backend/train.py --train

# Benchmark all 5 models (demo mode, no data needed)
python backend/benchmark.py --demo

# Benchmark on real data
python backend/benchmark.py --source citycam_test/ --device cuda
```

---

## Model Performance (Paper Results)

| Model | Accuracy | F1 | Latency ms | FPS |
|---|---|---|---|---|
| **Urban Pulse (YOLOv8n)** | **96.1%** | **94.8%** | **12.3** | **81** |
| YOLOv5s | 89.4% | 87.1% | 18.6 | 54 |
| EfficientDet-D1 | 91.2% | 89.5% | 24.1 | 41 |
| Faster R-CNN | 88.9% | 86.3% | 68.4 | 15 |
| SSD-MobileNet | 83.7% | 81.9% | 15.4 | 65 |

---

## System Efficiency (Paper Results)

| KPI | Fixed-Time | Urban Pulse | Change |
|---|---|---|---|
| Avg Wait Time | 42.3 s | 24.1 s | ↓43% |
| Throughput | 1,240 veh/hr | 1,527 veh/hr | ↑23% |
| Congestion Events | 18/hr | 7/hr | ↓61% |
| Fuel Saved | — | 14.8 L/100 veh | — |