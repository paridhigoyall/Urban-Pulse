"""
Urban Pulse v2
Adaptive Signal Controller

Responsibilities
----------------
• Dynamic green time calculation
• Emergency vehicle priority
• Traffic-aware signal optimization
• Signal state generation
• Recommendations

Author : Urban Pulse v2
"""

from __future__ import annotations


class SignalController:

    def __init__(
        self,
        base_green=15,
        alpha=1.25,
        min_green=8,
        max_green=90,
    ):
        self.base_green = base_green
        self.alpha = alpha
        self.min_green = min_green
        self.max_green = max_green

    # -----------------------------------------------------

    def calculate_green_time(

        self,

        predicted_density,

        congestion_index,

        emergency=False,

    ):

        if emergency:

            return self.max_green

        green = (

            self.base_green

            +

            self.alpha * predicted_density

        )

        # Extra extension if congestion is high

        if congestion_index > 0.60:

            green += 8

        elif congestion_index > 0.40:

            green += 4

        green = max(

            self.min_green,

            green

        )

        green = min(

            self.max_green,

            green

        )

        return round(green, 1)

    # -----------------------------------------------------

    @staticmethod

    def determine_signal(

        congestion_index

    ):

        if congestion_index < 0.25:

            return "GREEN"

        elif congestion_index < 0.60:

            return "YELLOW"

        else:

            return "RED"

    # -----------------------------------------------------

    @staticmethod

    def congestion_level(

        congestion_index

    ):

        if congestion_index < 0.25:

            return "LOW"

        elif congestion_index < 0.60:

            return "MEDIUM"

        else:

            return "HIGH"

    # -----------------------------------------------------

    @staticmethod

    def recommendation(

        congestion_index,

        emergency=False,

    ):

        if emergency:

            return "Emergency vehicle detected. Give immediate priority."

        if congestion_index < 0.25:

            return "Traffic flowing normally."

        elif congestion_index < 0.60:

            return "Increase monitoring."

        else:

            return "Extend green phase and reroute traffic."

    # -----------------------------------------------------

    def evaluate(

        self,

        predicted_density,

        congestion_index,

        emergency=False,

    ):

        green = self.calculate_green_time(

            predicted_density,

            congestion_index,

            emergency,

        )

        signal = self.determine_signal(

            congestion_index

        )

        level = self.congestion_level(

            congestion_index

        )

        recommendation = self.recommendation(

            congestion_index,

            emergency,

        )

        return {

            "green_time": green,

            "signal": signal,

            "traffic_level": level,

            "emergency": emergency,

            "recommendation": recommendation,

        }


# -----------------------------------------------------
# Test
# -----------------------------------------------------

if __name__ == "__main__":

    controller = SignalController()

    tests = [

        (0.05, 0.12),

        (0.10, 0.32),

        (0.18, 0.55),

        (0.30, 0.82),

    ]

    for density, congestion in tests:

        print()

        print(

            controller.evaluate(

                predicted_density=density,

                congestion_index=congestion,

            )

        )

    print()

    print(

        controller.evaluate(

            predicted_density=0.15,

            congestion_index=0.40,

            emergency=True,

        )

    )