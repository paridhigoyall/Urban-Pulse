from datetime import datetime
from pathlib import Path
import json


class ReportGenerator:

    def __init__(self, output_dir="outputs/reports"):

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def generate(self, statistics):

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        report_file = (
            self.output_dir /
            f"report_{timestamp}.json"
        )

        with open(
            report_file,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                statistics,
                f,
                indent=4
            )

        return str(report_file)