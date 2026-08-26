"""
Urban Pulse v2
Visualization Module

Responsibilities
----------------
• Draw vehicle detections
• Draw license plates
• Display traffic statistics
• Render final output frame

Author : Urban Pulse v2
"""

import cv2


class Visualizer:

    def __init__(self):
        pass

    # --------------------------------------------------
    # Vehicle Detection Boxes
    # --------------------------------------------------

    def draw_detections(
        self,
        frame,
        detections,
    ):

        for det in detections:

            x1, y1, x2, y2 = det["bbox"]

            label = det["class"]

            conf = det["confidence"]

            cv2.rectangle(

                frame,

                (x1, y1),

                (x2, y2),

                (0, 255, 0),

                2,

            )

            cv2.putText(

                frame,

                f"{label} {conf:.2f}",

                (x1, y1 - 10),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.5,

                (0, 255, 0),

                2,

            )

        return frame

    # --------------------------------------------------
    # License Plate Boxes
    # --------------------------------------------------

    def draw_plates(
        self,
        frame,
        plates,
    ):

        for plate in plates:

            if not plate["valid"]:
                continue

            x1, y1, x2, y2 = plate["bbox"]

            cv2.rectangle(

                frame,

                (x1, y1),

                (x2, y2),

                (255, 0, 0),

                2,

            )

            cv2.putText(

                frame,

                plate["plate"],

                (x1, y1 - 8),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (255, 0, 0),

                2,

            )

        return frame

    # --------------------------------------------------
    # Main Rendering
    # --------------------------------------------------

    def render(
        self,
        frame,
        detections,
        plates,
        vehicle_count,
        density,
        predicted_density,
        green_time,
        fps,
        signal,
    ):

        # Draw vehicles
        frame = self.draw_detections(
            frame,
            detections,
        )

        # Draw detected plates
        frame = self.draw_plates(
            frame,
            plates,
        )

        # Dashboard information
        info = [

            f"Vehicles : {vehicle_count}",

            f"Density : {density:.3f}",

            f"Predicted : {predicted_density:.3f}",

            f"Green Time : {green_time:.1f}s",

            f"Signal : {signal}",

            f"FPS : {fps:.1f}",

        ]

        y = 30

        for text in info:

            cv2.putText(

                frame,

                text,

                (20, y),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (0, 255, 255),

                2,

            )

            y += 30

        return frame