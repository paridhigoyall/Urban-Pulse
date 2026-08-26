"""
Urban Pulse v2
----------------
Image Preprocessing Module

Responsibilities:
- Resize frame
- CLAHE enhancement
- Gamma correction
- Night enhancement
- Gaussian denoise
- ROI masking
- Brightness analysis

Author: Urban Pulse v2
"""

from __future__ import annotations

import cv2
import numpy as np


class FramePreprocessor:
    """
    Image preprocessing pipeline for traffic videos.
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        clahe_clip: float = 2.5,
        clahe_grid=(8, 8),
    ):
        self.width = width
        self.height = height

        self.clahe = cv2.createCLAHE(
            clipLimit=clahe_clip,
            tileGridSize=clahe_grid
        )

    # ---------------------------------------------------------
    # Resize
    # ---------------------------------------------------------

    def resize(self, frame):
        return cv2.resize(
            frame,
            (self.width, self.height),
            interpolation=cv2.INTER_LINEAR,
        )

    # ---------------------------------------------------------
    # Brightness
    # ---------------------------------------------------------

    @staticmethod
    def brightness(frame):

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(gray.mean())

    # ---------------------------------------------------------
    # Gamma
    # ---------------------------------------------------------

    @staticmethod
    def gamma(frame, gamma=1.4):

        inv = 1.0 / gamma

        table = np.array(
            [((i / 255.0) ** inv) * 255 for i in np.arange(256)],
            dtype=np.uint8,
        )

        return cv2.LUT(frame, table)

    # ---------------------------------------------------------
    # CLAHE
    # ---------------------------------------------------------

    def clahe_enhance(self, frame):

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

        l, a, b = cv2.split(lab)

        l = self.clahe.apply(l)

        merged = cv2.merge((l, a, b))

        return cv2.cvtColor(
            merged,
            cv2.COLOR_LAB2BGR,
        )

    # ---------------------------------------------------------
    # Denoise
    # ---------------------------------------------------------

    @staticmethod
    def denoise(frame):

        return cv2.GaussianBlur(
            frame,
            (5, 5),
            0,
        )

    # ---------------------------------------------------------
    # ROI
    # ---------------------------------------------------------

    @staticmethod
    def apply_roi(frame, vertices=None):

        if vertices is None:
            return frame

        mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        cv2.fillPoly(mask, [np.array(vertices)], 255)

        return cv2.bitwise_and(frame, frame, mask=mask)

    # ---------------------------------------------------------
    # Complete Pipeline
    # ---------------------------------------------------------

    def process(
        self,
        frame,
        roi_vertices=None,
    ):
        """
        Returns
        -------
        processed_frame
        """

        frame = self.resize(frame)

        frame = self.apply_roi(
            frame,
            roi_vertices,
        )

        brightness = self.brightness(frame)

        # Night enhancement

        if brightness < 85:

            frame = self.gamma(frame, 1.8)

            frame = self.clahe_enhance(frame)

        else:

            frame = self.clahe_enhance(frame)

        frame = self.denoise(frame)

        return frame

    # ---------------------------------------------------------
    # Utility
    # ---------------------------------------------------------

    def info(self, frame):

        h, w = frame.shape[:2]

        return {
            "width": w,
            "height": h,
            "brightness": round(
                self.brightness(frame),
                2,
            ),
        }


if __name__ == "__main__":

    image = cv2.imread("../../samples/test.jpg")

    if image is None:

        print("No sample image found.")

    else:

        processor = FramePreprocessor()

        output = processor.process(image)

        print(processor.info(output))

        cv2.imshow("Original", image)

        cv2.imshow("Processed", output)

        cv2.waitKey(0)

        cv2.destroyAllWindows()