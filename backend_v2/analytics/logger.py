"""
Urban Pulse v2
Analytics Logger

Responsibilities
----------------
• Session logging
• CSV logging
• JSON export
• Runtime statistics
• Report generation support

Author : Urban Pulse v2
"""

from pathlib import Path
from datetime import datetime
import pandas as pd
import json


class TrafficLogger:

    def __init__(self, log_dir="outputs/logs"):

        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        self.session_id = timestamp

        self.csv_file = (
            self.log_dir /
            f"traffic_{timestamp}.csv"
        )

        self.json_file = (
            self.log_dir /
            f"traffic_{timestamp}.json"
        )

        self.records = []

        self.columns = [

            "timestamp",
            "vehicle_count",
            "density",
            "occupancy",
            "traffic_level",
            "congestion_index",
            "predicted_density",
            "prediction_method",
            "green_time",
            "signal",
            "fps",
            "plates"

        ]

        pd.DataFrame(
            columns=self.columns
        ).to_csv(
            self.csv_file,
            index=False,
        )

    # --------------------------------------------------

    def log(

        self,

        vehicle_count,

        density,

        occupancy,

        traffic_level,

        congestion_index,

        predicted_density,

        prediction_method,

        green_time,

        signal,

        fps,

        plates=None,

    ):

        record = {

            "timestamp":
                datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),

            "vehicle_count":
                vehicle_count,

            "density":
                density,

            "occupancy":
                occupancy,

            "traffic_level":
                traffic_level,

            "congestion_index":
                congestion_index,

            "predicted_density":
                predicted_density,

            "prediction_method":
                prediction_method,

            "green_time":
                green_time,

            "signal":
                signal,

            "fps":
                round(fps,2),

            "plates":
                plates or []

        }

        self.records.append(record)

        csv_record = record.copy()

        csv_record["plates"] = "|".join(
            csv_record["plates"]
        )

        pd.DataFrame(
            [csv_record]
        ).to_csv(

            self.csv_file,

            mode="a",

            header=False,

            index=False,

        )

    # --------------------------------------------------

    def export_json(self):

        with open(

            self.json_file,

            "w",

            encoding="utf-8",

        ) as f:

            json.dump(

                self.records,

                f,

                indent=4,

            )

        return str(self.json_file)

    # --------------------------------------------------

    def summary(self):

        if not self.records:

            return {}

        df = pd.DataFrame(
            self.records
        )

        return {

            "frames":

                len(df),

            "average_density":

                round(
                    df["density"].mean(),
                    4,
                ),

            "peak_density":

                round(
                    df["density"].max(),
                    4,
                ),

            "average_fps":

                round(
                    df["fps"].mean(),
                    2,
                ),

            "maximum_vehicles":

                int(
                    df["vehicle_count"].max()
                ),

        }