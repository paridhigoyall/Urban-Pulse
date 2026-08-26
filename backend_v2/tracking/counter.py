"""
Urban Pulse v2
Vehicle Counter

Responsibilities
----------------
• Count unique tracked vehicles
• Count active vehicles
• Class-wise statistics
• Throughput estimation

Author: Urban Pulse v2
"""

from collections import defaultdict
from datetime import datetime


class VehicleCounter:

    def __init__(self):

        self.unique_ids = set()
        self.class_counts = defaultdict(int)
        self.timestamps = []

    # -----------------------------------------------------

    def update(self, tracked_objects):

        active_count = len(tracked_objects)

        for object_id, vehicle in tracked_objects.items():

            if object_id not in self.unique_ids:

                self.unique_ids.add(object_id)

                self.timestamps.append(
                    datetime.now()
                )

                cls = vehicle["class"]

                self.class_counts[cls] += 1

        return self.summary(active_count)

    # -----------------------------------------------------

    @property
    def total_unique(self):

        return len(self.unique_ids)

    # -----------------------------------------------------

    def throughput_per_minute(self):

        if len(self.timestamps) < 2:
            return 0

        duration = (
            self.timestamps[-1]
            -
            self.timestamps[0]
        ).total_seconds()

        if duration <= 0:
            return 0

        return round(
            len(self.timestamps) /
            (duration / 60),
            2,
        )

    # -----------------------------------------------------

    def summary(self, active_count):

        return {

            "active_vehicles": active_count,

            "unique_vehicles": self.total_unique,

            "throughput_per_minute":
                self.throughput_per_minute(),

            "class_counts":
                dict(self.class_counts),

        }

    # -----------------------------------------------------

    def reset(self):

        self.unique_ids.clear()
        self.class_counts.clear()
        self.timestamps.clear()