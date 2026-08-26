"""
Urban Pulse v2
Detection Post-Processing Module

Responsibilities
----------------
• Non-Maximum Suppression (NMS)
• Confidence thresholding
• Bounding box clipping & normalization
• Filter duplicate vehicle detections

Author: Urban Pulse v2
"""

from __future__ import annotations

import numpy as np
import cv2


def compute_iou(box1, box2):
    """
    Compute Intersection over Union (IoU) of two boxes (x1, y1, x2, y2).
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union_area = box1_area + box2_area - inter_area

    if union_area == 0:
        return 0.0

    return inter_area / float(union_area)


def non_max_suppression(detections, iou_threshold=0.45):
    """
    Perform Non-Maximum Suppression on list of detection dicts.
    Each dict must have 'bbox': (x1,y1,x2,y2) and 'confidence'.
    """
    if not detections:
        return []

    sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    keep = []

    while sorted_dets:
        current = sorted_dets.pop(0)
        keep.append(current)

        sorted_dets = [
            d for d in sorted_dets
            if compute_iou(current["bbox"], d["bbox"]) < iou_threshold
        ]

    return keep


def clip_box(bbox, frame_width, frame_height):
    """
    Clip (x1, y1, x2, y2) to image dimensions [0, frame_width] x [0, frame_height].
    """
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(frame_width, int(x1)))
    y1 = max(0, min(frame_height, int(y1)))
    x2 = max(0, min(frame_width, int(x2)))
    y2 = max(0, min(frame_height, int(y2)))
    return (x1, y1, x2, y2)


class DetectionPostProcessor:

    def __init__(self, min_confidence=0.40, iou_threshold=0.45):
        self.min_confidence = min_confidence
        self.iou_threshold = iou_threshold

    def process(self, detections, frame_shape):
        """
        Filter detections by confidence, clip boxes, and apply NMS.
        """
        height, width = frame_shape[:2]
        filtered = []

        for det in detections:
            if det.get("confidence", 0) < self.min_confidence:
                continue

            det["bbox"] = clip_box(det["bbox"], width, height)
            w = det["bbox"][2] - det["bbox"][0]
            h = det["bbox"][3] - det["bbox"][1]

            if w <= 0 or h <= 0:
                continue

            det["width"] = w
            det["height"] = h
            det["area"] = w * h
            det["center"] = (det["bbox"][0] + w // 2, det["bbox"][1] + h // 2)
            filtered.append(det)

        return non_max_suppression(filtered, self.iou_threshold)
