"""
Urban Pulse v2
Traffic Density Prediction Engine

Responsibilities
----------------
• Density history management
• Weighted Moving Average prediction
• Moving Average prediction
• LSTM-ready interface
• Trend analysis
• Prediction confidence

Author : Urban Pulse v2
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np


class TrafficPredictor:

    def __init__(
        self,
        history_size=30,
        lstm_model_path=None,
    ):

        self.history = deque(
            maxlen=history_size
        )

        self.history_size = history_size

        self.lstm_available = False

        self.lstm_model_path = lstm_model_path

        if lstm_model_path:

            if Path(lstm_model_path).exists():

                self.lstm_available = True

    # -----------------------------------------------------

    def update(self, density):

        density = float(density)

        self.history.append(density)

        if len(self.history) < 3:

            prediction = density

            method = "Current Value"

        elif self.lstm_available:

            prediction = self.lstm_predict()

            method = "LSTM"

        else:

            prediction = self.weighted_average()

            method = "Weighted Average"

        return {

            "current_density": density,

            "predicted_density": round(
                prediction,
                4
            ),

            "trend": self.trend(),

            "confidence": self.confidence(),

            "history_size": len(self.history),

            "method": method,

        }

    # -----------------------------------------------------

    def moving_average(self):

        return float(
            np.mean(self.history)
        )

    # -----------------------------------------------------

    def weighted_average(self):

        values = np.array(self.history)

        weights = np.arange(
            1,
            len(values) + 1
        )

        prediction = np.average(
            values,
            weights=weights
        )

        return float(prediction)

    # -----------------------------------------------------

    def lstm_predict(self):

        """
        Placeholder.

        Future implementation:

        Load trained LSTM

        Predict next density

        Return float
        """

        return self.weighted_average()

    # -----------------------------------------------------

    def trend(self):

        if len(self.history) < 2:
            return "STABLE"

        last = self.history[-1]

        prev = self.history[-2]

        diff = last - prev

        if diff > 0.01:
            return "INCREASING"

        if diff < -0.01:
            return "DECREASING"

        return "STABLE"

    # -----------------------------------------------------

    def confidence(self):

        if len(self.history) < 5:

            return 0.50

        std = np.std(self.history)

        confidence = 1 - min(std, 1)

        return round(
            confidence,
            2
        )

    # -----------------------------------------------------

    def statistics(self):

        if not self.history:

            return {}

        return {

            "minimum":

                round(
                    min(self.history),
                    4
                ),

            "maximum":

                round(
                    max(self.history),
                    4
                ),

            "average":

                round(
                    np.mean(self.history),
                    4
                ),

            "trend":

                self.trend(),

            "confidence":

                self.confidence(),

        }

    # -----------------------------------------------------

    def reset(self):

        self.history.clear()


# -----------------------------------------------------
# Test
# -----------------------------------------------------

if __name__ == "__main__":

    predictor = TrafficPredictor()

    sample = [

        0.03,
        0.04,
        0.05,
        0.07,
        0.10,
        0.13,
        0.18,
        0.21,

    ]

    for density in sample:

        print(
            predictor.update(
                density
            )
        )

    print()

    print(
        predictor.statistics()
    )