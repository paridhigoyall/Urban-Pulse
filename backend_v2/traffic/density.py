"""
Urban Pulse v2
Traffic Density Engine

Responsibilities
----------------
• Vehicle density calculation
• Road occupancy calculation
• Average vehicle area
• Road utilization
• Congestion index
• Traffic level classification

Author : Urban Pulse v2
"""

from __future__ import annotations


class DensityCalculator:

    def __init__(self, zone_area=200.0):

        self.zone_area = float(zone_area)

    # --------------------------------------------------

    def calculate_density(self, vehicle_count):

        if self.zone_area <= 0:
            return 0.0

        return vehicle_count / self.zone_area

    # --------------------------------------------------

    @staticmethod
    def calculate_vehicle_area(detections):

        total_area = 0

        for det in detections:
            total_area += det.get("area", 0)

        return total_area

    # --------------------------------------------------

    def calculate_occupancy(self, detections, frame_shape):

        frame_area = frame_shape[0] * frame_shape[1]

        if frame_area == 0:
            return 0.0

        vehicle_area = self.calculate_vehicle_area(detections)

        occupancy = (vehicle_area / frame_area) * 100

        return round(occupancy, 2)

    # --------------------------------------------------

    def average_vehicle_area(self, detections):

        if len(detections) == 0:
            return 0

        return round(
            self.calculate_vehicle_area(detections) /
            len(detections),
            2
        )

    # --------------------------------------------------

    def road_utilization(self, detections, frame_shape):

        frame_area = frame_shape[0] * frame_shape[1]

        if frame_area == 0:
            return 0.0

        utilization = (
            self.calculate_vehicle_area(detections)
            /
            frame_area
        )

        return round(utilization, 4)

    # --------------------------------------------------

    @staticmethod
    def congestion_index(density, utilization):

        score = (

            0.4 * density

            +

            0.6 * utilization

        )

        return round(
            min(score, 1.0),
            4
        )

    # --------------------------------------------------

    @staticmethod
    def traffic_level(congestion):

        if congestion < 0.20:
            return "LOW"

        if congestion < 0.50:
            return "MEDIUM"

        return "HIGH"

    # --------------------------------------------------

    def evaluate(self, detections, frame_shape):

        vehicle_count = len(detections)

        density = self.calculate_density(
            vehicle_count
        )

        occupancy = self.calculate_occupancy(
            detections,
            frame_shape,
        )

        avg_vehicle_area = self.average_vehicle_area(
            detections
        )

        utilization = self.road_utilization(
            detections,
            frame_shape,
        )

        congestion = self.congestion_index(
            density,
            utilization,
        )

        level = self.traffic_level(
            congestion
        )

        return {

            "vehicle_count": vehicle_count,

            "density": round(density, 4),

            "occupancy": occupancy,

            "average_vehicle_area": avg_vehicle_area,

            "road_utilization": utilization,

            "congestion_index": congestion,

            "traffic_level": level,

        }


# --------------------------------------------------
# Test
# --------------------------------------------------

if __name__ == "__main__":

    detections = [

        {"area": 12000},

        {"area": 18000},

        {"area": 22000},

        {"area": 25000},

    ]

    frame_shape = (
        720,
        1280,
        3,
    )

    density = DensityCalculator()

    result = density.evaluate(
        detections,
        frame_shape,
    )

    print("\nDensity Engine\n")

    for k, v in result.items():

        print(f"{k}: {v}")