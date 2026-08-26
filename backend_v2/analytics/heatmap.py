"""
Urban Pulse v2
Traffic Heatmap Generator

Responsibilities
----------------
• Collect vehicle positions
• Build cumulative heatmap
• Generate colored visualization
• Save heatmap image

Author : Urban Pulse v2
"""

from pathlib import Path
import cv2
import numpy as np


class TrafficHeatmap:

    def __init__(self):

        self.heatmap = None

        self.output_dir = Path("outputs/heatmaps")

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # -----------------------------------------------------

    def update(self, detections, frame_shape):

        height, width = frame_shape[:2]

        if self.heatmap is None:

            self.heatmap = np.zeros(
                (height, width),
                dtype=np.float32,
            )

        for det in detections:

            cx, cy = det["center"]

            cv2.circle(

                self.heatmap,

                (int(cx), int(cy)),

                25,

                1,

                -1,

            )

    # -----------------------------------------------------

    def generate(self):

        if self.heatmap is None:

            return None

        normalized = cv2.normalize(

            self.heatmap,

            None,

            0,

            255,

            cv2.NORM_MINMAX,

        )

        normalized = normalized.astype(np.uint8)

        colored = cv2.applyColorMap(

            normalized,

            cv2.COLORMAP_JET,

        )

        return colored

    # -----------------------------------------------------

    def overlay(self, frame, alpha=0.45):

        heat = self.generate()

        if heat is None:

            return frame

        if heat.shape[:2] != frame.shape[:2]:

            heat = cv2.resize(

                heat,

                (frame.shape[1], frame.shape[0]),

            )

        return cv2.addWeighted(

            frame,

            1 - alpha,

            heat,

            alpha,

            0,

        )

    # -----------------------------------------------------

    def save(self):

        heat = self.generate()

        if heat is None:
            return None

        self.output_dir.mkdir(parents=True, exist_ok=True)
        output = self.output_dir / "traffic_heatmap.png"

        cv2.imwrite(

            str(output),

            heat,

        )

        return str(output)

    # -----------------------------------------------------

    def reset(self):

        self.heatmap = None


# ---------------------------------------------------------
# Test
# ---------------------------------------------------------

if __name__ == "__main__":

    heatmap = TrafficHeatmap()

    shape = (720, 1280, 3)

    for i in range(200):

        heatmap.update(

            [

                {

                    "center":

                    (

                        np.random.randint(150,1100),

                        np.random.randint(150,600)

                    )

                }

            ],

            shape,

        )

    file = heatmap.save()

    print(file)