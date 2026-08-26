"""
Urban Pulse v2
Utility Functions

Common helper functions used across the project.

Author: Urban Pulse v2
"""

from __future__ import annotations

import csv
import logging
import time
from datetime import datetime, UTC
from pathlib import Path

import cv2
import numpy as np


# ==========================================================
# Logging
# ==========================================================

LOG_FORMAT = "[%(levelname)s] %(message)s"

logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
)

logger = logging.getLogger("UrbanPulse")


# ==========================================================
# Time
# ==========================================================

def current_timestamp() -> str:
    """Return UTC timestamp in ISO format."""
    return datetime.now(UTC).isoformat()


# ==========================================================
# Video
# ==========================================================

def open_video(source):
    """
    Open webcam/video safely.

    Parameters
    ----------
    source : int | str

    Returns
    -------
    cv2.VideoCapture
    """

    if isinstance(source, str):

        if source.isdigit():
            source = int(source)

        else:
            source = str(Path(source))

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source:\n{source}")

    return cap


# ==========================================================
# FPS Counter
# ==========================================================

class FPSCounter:

    def __init__(self):

        self.start = time.time()

        self.frames = 0

    def update(self):

        self.frames += 1

    @property
    def fps(self):

        elapsed = time.time() - self.start

        if elapsed == 0:
            return 0.0

        return self.frames / elapsed


# ==========================================================
# Directories
# ==========================================================

def ensure_dir(path):

    path = Path(path)

    path.mkdir(parents=True, exist_ok=True)

    return path


# ==========================================================
# CSV
# ==========================================================

def append_csv(file_path, fieldnames, row):

    file_path = Path(file_path)

    ensure_dir(file_path.parent)

    exists = file_path.exists()

    with open(file_path, "a", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not exists:
            writer.writeheader()

        writer.writerow(row)


# ==========================================================
# Drawing
# ==========================================================

GREEN = (0, 255, 0)
RED = (0, 0, 255)
BLUE = (255, 0, 0)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)


def draw_text(
    frame,
    text,
    x,
    y,
    color=GREEN,
    scale=0.7,
    thickness=2,
):

    cv2.putText(
        frame,
        str(text),
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_box(
    frame,
    box,
    color=GREEN,
    thickness=2,
):

    x1, y1, x2, y2 = map(int, box)

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        thickness,
    )


# ==========================================================
# Save Image
# ==========================================================

def save_image(image, path):

    path = Path(path)

    ensure_dir(path.parent)

    cv2.imwrite(str(path), image)


# ==========================================================
# Resize
# ==========================================================

def resize_keep_aspect(image, width=1280):

    h, w = image.shape[:2]

    scale = width / w

    new_h = int(h * scale)

    return cv2.resize(image, (width, new_h))


# ==========================================================
# Density Level
# ==========================================================

def density_level(density):

    if density < 5:
        return "LOW"

    if density < 15:
        return "MEDIUM"

    return "HIGH"


# ==========================================================
# Color Map
# ==========================================================

def density_color(level):

    if level == "LOW":
        return GREEN

    if level == "MEDIUM":
        return YELLOW

    return RED


# ==========================================================
# Banner
# ==========================================================

def print_banner():

    print("=" * 60)
    print("           Urban Pulse v2")
    print("=" * 60)