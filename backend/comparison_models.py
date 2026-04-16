"""
Urban Pulse - Comparison Models
================================
All four models benchmarked in the paper, implemented under a common
interface so experiments are reproducible on identical hardware.

Models
------
1. YOLOv5s
2. EfficientDet-D1
3. Faster R-CNN (ResNet-50 FPN)
4. SSD-MobileNetV2

Common interface
----------------
Each model exposes:
    .detect(frame) → (detections, latency_ms)

where detections = [{"bbox", "class_id", "confidence"}, …]

Usage
-----
    from comparison_models import get_model
    model = get_model("yolov5s")
    dets, ms = model.detect(frame)
"""

import time
import numpy as np
import torch
import torchvision
import cv2
from abc import ABC, abstractmethod
from effdet import create_model, get_efficientdet_config  # type: ignore
from effdet.config.model_config import efficientdet_model_param_dict  # type: ignore

COCO_VEHICLE_IDS = {2: "car", 5: "bus", 3: "motorcycle"}
CONF_THRESHOLD   = 0.40
IOU_THRESHOLD    = 0.45


# ──────────────────────────────────────────────
# Base class
# ──────────────────────────────────────────────
class BaseDetector(ABC):
    name: str = "base"

    @abstractmethod
    def _load_model(self): ...

    @abstractmethod
    def _infer(self, tensor: torch.Tensor) -> list: ...

    def detect(self, frame: np.ndarray) -> tuple[list, float]:
        """
        Parameters
        ----------
        frame : BGR numpy array (H×W×3)

        Returns
        -------
        (detections, latency_ms)
        detections : [{"bbox":(x1,y1,x2,y2), "class_id":int, "confidence":float}]
        latency_ms : wall-clock inference time including pre/post-processing
        """
        t0     = time.perf_counter()
        tensor = self._preprocess(frame)
        raw    = self._infer(tensor)
        dets   = self._postprocess(raw, frame.shape)
        ms     = (time.perf_counter() - t0) * 1000
        return dets, ms

    @staticmethod
    def _preprocess(frame: np.ndarray) -> torch.Tensor:
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t     = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        return t.unsqueeze(0)

    def _postprocess(self, raw, shape) -> list:
        """Default: filter by vehicle class and confidence threshold."""
        detections = []
        for r in raw:
            for box, label, score in zip(
                r["boxes"], r["labels"], r["scores"]
            ):
                if float(score) < CONF_THRESHOLD:
                    continue
                cid = int(label)
                if cid not in COCO_VEHICLE_IDS:
                    continue
                x1, y1, x2, y2 = box.int().tolist()
                detections.append({
                    "bbox":       (x1, y1, x2, y2),
                    "class_id":   cid,
                    "class_name": COCO_VEHICLE_IDS[cid],
                    "confidence": float(score),
                })
        return detections


# ──────────────────────────────────────────────
# 1. YOLOv5s
# ──────────────────────────────────────────────
class YOLOv5sDetector(BaseDetector):
    """
    Ultralytics YOLOv5s via torch.hub.
    Paper result: 89.4% accuracy, 18.6 ms / frame.
    """
    name = "YOLOv5s"

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model  = self._load_model()

    def _load_model(self):
        model = torch.hub.load(
            "ultralytics/yolov5", "yolov5s", pretrained=True, verbose=False
        )
        model.to(self.device)
        model.conf  = CONF_THRESHOLD
        model.iou   = IOU_THRESHOLD
        model.classes = list(COCO_VEHICLE_IDS.keys())
        model.eval()
        return model

    def _infer(self, tensor):
        # YOLOv5 hub accepts numpy/path/PIL; bypass base preprocess
        return None   # handled in detect()

    def detect(self, frame: np.ndarray) -> tuple[list, float]:
        t0      = time.perf_counter()
        results = self.model(frame[..., ::-1])   # BGR → RGB
        ms      = (time.perf_counter() - t0) * 1000

        dets = []
        for *xyxy, conf, cls in results.xyxy[0].cpu().numpy():
            cid = int(cls)
            if cid not in COCO_VEHICLE_IDS:
                continue
            x1, y1, x2, y2 = map(int, xyxy)
            dets.append({
                "bbox":       (x1, y1, x2, y2),
                "class_id":   cid,
                "class_name": COCO_VEHICLE_IDS[cid],
                "confidence": float(conf),
            })
        return dets, ms


# ──────────────────────────────────────────────
# 2. EfficientDet-D1
# ──────────────────────────────────────────────
class EfficientDetDetector(BaseDetector):
    """
    EfficientDet-D1 via the effdet library.
    Paper result: 91.2% accuracy, 24.1 ms / frame.

    Install: pip install effdet
    """
    name = "EfficientDet-D1"

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model  = self._load_model()

    def _load_model(self):
        try:
            from effdet import create_model, get_efficientdet_config
            from effdet.config.model_config import efficientdet_model_param_dict

            config = get_efficientdet_config("tf_efficientdet_d1")
            model  = create_model(
                "tf_efficientdet_d1",
                bench_task="predict",
                num_classes=90,           # COCO
                pretrained=True,
            )
            model.to(self.device)
            model.eval()
            return model
        except ImportError:
            print("[EfficientDet] 'effdet' not installed. "
                  "pip install effdet  →  using dummy model.")
            return None

    def _infer(self, tensor: torch.Tensor) -> list:
        if self.model is None:
            return [{"boxes": torch.zeros((0, 4)),
                     "labels": torch.zeros(0, dtype=torch.long),
                     "scores": torch.zeros(0)}]
        tensor = tensor.to(self.device)
        # effdet expects (B, C, H, W) resized to model input size
        tensor = torch.nn.functional.interpolate(
            tensor, size=(640, 640), mode="bilinear", align_corners=False
        )
        with torch.no_grad():
            detections = self.model(tensor)   # returns (B, N, 6) [y1,x1,y2,x2,score,cls]
        results = []
        for det in detections:
            det    = det.cpu()
            boxes  = det[:, :4]              # [y1,x1,y2,x2]
            scores = det[:, 4]
            labels = det[:, 5].long() + 1    # 0-indexed → COCO 1-indexed
            # Convert [y1,x1,y2,x2] → [x1,y1,x2,y2]
            boxes  = boxes[:, [1, 0, 3, 2]]
            results.append({"boxes": boxes, "labels": labels, "scores": scores})
        return results


# ──────────────────────────────────────────────
# 3. Faster R-CNN (ResNet-50 FPN)
# ──────────────────────────────────────────────
class FasterRCNNDetector(BaseDetector):
    """
    torchvision Faster R-CNN with ResNet-50 FPN backbone.
    Paper result: 88.9% accuracy, 68.4 ms / frame.
    """
    name = "Faster R-CNN"

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model  = self._load_model()

    def _load_model(self):
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        )
        model.to(self.device)
        model.eval()
        return model

    def _infer(self, tensor: torch.Tensor) -> list:
        tensor = [tensor[0].to(self.device)]
        with torch.no_grad():
            return self.model(tensor)


# ──────────────────────────────────────────────
# 4. SSD-MobileNetV2
# ──────────────────────────────────────────────
class SSDMobileNetDetector(BaseDetector):
    """
    torchvision SSD with MobileNetV3-Large backbone.
    (Closest available to SSD-MobileNetV2 in torchvision 0.15+)
    Paper result: 83.7% accuracy, 15.4 ms / frame.
    """
    name = "SSD-MobileNet"

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model  = self._load_model()

    def _load_model(self):
        model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
            weights=torchvision.models.detection.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        )
        model.to(self.device)
        model.eval()
        return model

    def _infer(self, tensor: torch.Tensor) -> list:
        tensor = [tensor[0].to(self.device)]
        with torch.no_grad():
            return self.model(tensor)


# ──────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────
_REGISTRY = {
    "yolov5s":       YOLOv5sDetector,
    "efficientdet":  EfficientDetDetector,
    "fasterrcnn":    FasterRCNNDetector,
    "ssd":           SSDMobileNetDetector,
}

def get_model(name: str, device: str = "cpu") -> BaseDetector:
    """
    Factory function.

    Parameters
    ----------
    name   : one of "yolov5s", "efficientdet", "fasterrcnn", "ssd"
    device : "cpu" or "cuda"
    """
    key = name.lower().replace("-", "").replace("_", "")
    # fuzzy match
    for k, cls in _REGISTRY.items():
        if k in key or key in k:
            return cls(device=device)
    raise ValueError(f"Unknown model '{name}'. "
                     f"Choose from: {list(_REGISTRY.keys())}")