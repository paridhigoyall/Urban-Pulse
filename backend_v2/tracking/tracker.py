"""
Urban Pulse v2
Production Centroid Tracker

Responsibilities
----------------
• Assign unique IDs
• Track vehicles across frames
• Maintain trajectories
• Preserve detection metadata
• Remove disappeared vehicles

Author: Urban Pulse v2
"""

from collections import OrderedDict
import numpy as np


class CentroidTracker:

    def __init__(self, max_disappeared=25, max_distance=80):

        self.next_object_id = 0

        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.tracks = OrderedDict()

        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    # ---------------------------------------------------------

    def register(self, detection):

        object_id = self.next_object_id

        detection = detection.copy()
        detection["id"] = object_id

        self.objects[object_id] = detection
        self.disappeared[object_id] = 0
        self.tracks[object_id] = [detection["center"]]

        self.next_object_id += 1

    # ---------------------------------------------------------

    def deregister(self, object_id):

        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.tracks[object_id]

    # ---------------------------------------------------------

    def update(self, detections):

        if len(detections) == 0:

            remove = []

            for object_id in list(self.disappeared.keys()):

                self.disappeared[object_id] += 1

                if self.disappeared[object_id] >= self.max_disappeared:
                    remove.append(object_id)

            for object_id in remove:
                self.deregister(object_id)

            return self.objects

        input_centroids = np.array(
            [det["center"] for det in detections]
        )

        if len(self.objects) == 0:

            for det in detections:
                self.register(det)

            return self.objects

        object_ids = list(self.objects.keys())

        object_centroids = np.array(
            [
                self.objects[obj]["center"]
                for obj in object_ids
            ]
        )

        D = np.linalg.norm(
            object_centroids[:, None] - input_centroids,
            axis=2,
        )

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for row, col in zip(rows, cols):

            if row in used_rows:
                continue

            if col in used_cols:
                continue

            if D[row, col] > self.max_distance:
                continue

            object_id = object_ids[row]

            detection = detections[col].copy()
            detection["id"] = object_id

            self.objects[object_id] = detection

            self.disappeared[object_id] = 0

            self.tracks[object_id].append(
                detection["center"]
            )

            used_rows.add(row)
            used_cols.add(col)

        unused_rows = set(range(D.shape[0])) - used_rows
        unused_cols = set(range(D.shape[1])) - used_cols

        for row in unused_rows:
            object_id = object_ids[row]
            self.disappeared[object_id] += 1
            if self.disappeared[object_id] >= self.max_disappeared:
                self.deregister(object_id)

        for col in unused_cols:
            self.register(detections[col])

        return self.objects

    # ---------------------------------------------------------

    def get_tracks(self):

        return self.tracks

    # ---------------------------------------------------------

    def active_tracks(self):

        return len(self.objects)