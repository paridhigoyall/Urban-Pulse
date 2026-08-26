"""
Urban Pulse v2
Traffic Statistics Engine

Responsibilities
----------------
• Running statistics
• Traffic KPIs
• Congestion analysis
• Throughput analysis
• Trend detection

Author : Urban Pulse v2
"""

from __future__ import annotations

from datetime import datetime
import numpy as np


class TrafficStatistics:

    def __init__(self):

        self.start_time = datetime.now()

        self.vehicle_counts = []
        self.densities = []
        self.occupancies = []
        self.fps_values = []
        self.green_times = []
        self.predicted_densities = []

    # -----------------------------------------------------

    def update(

        self,

        vehicle_count,

        density,

        occupancy,

        fps,

        green_time=None,

        predicted_density=None,

    ):

        self.vehicle_counts.append(vehicle_count)

        self.densities.append(density)

        self.occupancies.append(occupancy)

        self.fps_values.append(fps)

        if green_time is not None:
            self.green_times.append(green_time)

        if predicted_density is not None:
            self.predicted_densities.append(
                predicted_density
            )

    # -----------------------------------------------------

    @staticmethod
    def safe_mean(values):

        if len(values) == 0:
            return 0

        return round(
            float(np.mean(values)),
            2
        )

    # -----------------------------------------------------

    @staticmethod
    def safe_max(values):

        if len(values) == 0:
            return 0

        return round(float(max(values)), 2)

    # -----------------------------------------------------

    @staticmethod
    def safe_min(values):

        if len(values) == 0:
            return 0

        return round(float(min(values)), 2)

    # -----------------------------------------------------

    def trend(self):

        if len(self.densities) < 2:

            return "STABLE"

        diff = self.densities[-1] - self.densities[-2]

        if diff > 0.01:
            return "INCREASING"

        if diff < -0.01:
            return "DECREASING"

        return "STABLE"

    # -----------------------------------------------------

    def session_duration(self):

        duration = datetime.now() - self.start_time

        return round(
            duration.total_seconds(),
            1
        )

    # -----------------------------------------------------

    def congestion_level(self):

        avg = self.safe_mean(
            self.densities
        )

        if avg < 0.05:
            return "LOW"

        elif avg < 0.15:
            return "MEDIUM"

        else:
            return "HIGH"

    # -----------------------------------------------------

    def summary(self):

        return {

            "frames_processed":

                len(self.densities),

            "session_duration_seconds":

                self.session_duration(),

            "peak_vehicle_count":

                self.safe_max(
                    self.vehicle_counts
                ),

            "average_vehicle_count":

                self.safe_mean(
                    self.vehicle_counts
                ),

            "peak_density":

                self.safe_max(
                    self.densities
                ),

            "average_density":

                self.safe_mean(
                    self.densities
                ),

            "peak_occupancy":

                self.safe_max(
                    self.occupancies
                ),

            "average_occupancy":

                self.safe_mean(
                    self.occupancies
                ),

            "average_green_time":

                self.safe_mean(
                    self.green_times
                ),

            "average_prediction":

                self.safe_mean(
                    self.predicted_densities
                ),

            "average_fps":

                self.safe_mean(
                    self.fps_values
                ),

            "traffic_trend":

                self.trend(),

            "congestion_level":

                self.congestion_level(),

        }

    # -----------------------------------------------------

    def reset(self):

        self.__init__()


# -----------------------------------------------------
# Test
# -----------------------------------------------------

if __name__ == "__main__":

    stats = TrafficStatistics()

    samples = [

        (5,0.02,8,30,18,0.03),

        (9,0.04,12,30,20,0.05),

        (12,0.06,18,29,24,0.07),

        (18,0.10,26,29,31,0.11),

        (24,0.18,38,28,42,0.20),

    ]

    for s in samples:

        stats.update(*s)

    print()

    print(stats.summary())