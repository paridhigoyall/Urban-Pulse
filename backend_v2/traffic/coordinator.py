"""
Urban Pulse v2
Green Wave Coordinator

Responsibilities
----------------
• Multi-intersection coordination
• Green wave generation
• Corridor management
• Congestion balancing
• Smart city traffic optimization

Author : Urban Pulse v2
"""

from __future__ import annotations

from datetime import datetime


class Intersection:

    def __init__(self, intersection_id):

        self.id = intersection_id

        self.density = 0.0

        self.predicted_density = 0.0

        self.green_time = 15.0

        self.last_updated = None

    def update(
        self,
        density,
        predicted_density,
        green_time,
    ):

        self.density = density

        self.predicted_density = predicted_density

        self.green_time = green_time

        self.last_updated = datetime.now()


# --------------------------------------------------
# Coordinator
# --------------------------------------------------

class GreenWaveCoordinator:

    def __init__(self):

        self.intersections = {}

    # --------------------------------------------------

    def register_intersection(
        self,
        intersection_id,
    ):

        if intersection_id not in self.intersections:

            self.intersections[intersection_id] = (

                Intersection(
                    intersection_id
                )

            )

    # --------------------------------------------------

    def update_intersection(
        self,
        intersection_id,
        density,
        predicted_density,
        green_time,
    ):

        self.register_intersection(
            intersection_id
        )

        self.intersections[
            intersection_id
        ].update(

            density,

            predicted_density,

            green_time,

        )

    # --------------------------------------------------

    def corridor_status(self):

        result = {}

        for iid, obj in self.intersections.items():

            result[iid] = {

                "density":
                    round(
                        obj.density,
                        4
                    ),

                "predicted_density":
                    round(
                        obj.predicted_density,
                        4
                    ),

                "green_time":
                    round(
                        obj.green_time,
                        1
                    ),

            }

        return result

    # --------------------------------------------------

    def most_congested(self):

        if not self.intersections:
            return None

        return max(

            self.intersections.values(),

            key=lambda x:
            x.predicted_density

        )

    # --------------------------------------------------

    def coordinate(self):

        """
        Green wave logic.

        Higher density intersections
        receive priority.
        """

        if len(self.intersections) < 2:

            return self.corridor_status()

        busiest = self.most_congested()

        recommendations = {}

        for iid, obj in self.intersections.items():

            adjusted_green = obj.green_time

            if obj.id == busiest.id:

                adjusted_green += 10

            else:

                adjusted_green -= 3

            adjusted_green = max(
                8,
                adjusted_green
            )

            adjusted_green = min(
                90,
                adjusted_green
            )

            recommendations[iid] = {

                "recommended_green":
                    round(
                        adjusted_green,
                        1
                    ),

                "priority":

                    "HIGH"

                    if obj.id == busiest.id

                    else

                    "NORMAL",

            }

        return recommendations

    # --------------------------------------------------

    def network_congestion_index(self):

        if not self.intersections:
            return 0

        values = [

            x.predicted_density

            for x

            in self.intersections.values()

        ]

        return round(

            sum(values)

            /

            len(values),

            4

        )

    # --------------------------------------------------

    def summary(self):

        return {

            "total_intersections":

                len(
                    self.intersections
                ),

            "network_congestion":

                self.network_congestion_index(),

            "coordination":

                self.coordinate(),

        }


# --------------------------------------------------
# Test
# --------------------------------------------------

if __name__ == "__main__":

    coordinator = GreenWaveCoordinator()

    coordinator.update_intersection(

        "INT_01",

        density=0.10,

        predicted_density=0.15,

        green_time=30,

    )

    coordinator.update_intersection(

        "INT_02",

        density=0.22,

        predicted_density=0.30,

        green_time=45,

    )

    coordinator.update_intersection(

        "INT_03",

        density=0.12,

        predicted_density=0.14,

        green_time=28,

    )

    print()

    print("Green Wave Coordination")

    print("-----------------------")

    print()

    print(
        coordinator.summary()
    )