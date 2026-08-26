"""
Urban Pulse v2
ANPR Post Processing

Responsibilities
----------------
• Clean OCR text
• Correct common OCR mistakes
• Validate Indian number plates
• Standardize plate format

Author : Urban Pulse v2
"""

from __future__ import annotations

import re


class PlatePostProcessor:

    def __init__(self):

        # Indian registration format
        self.pattern = re.compile(
            r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$"
        )

        self.corrections = {

            "O": "0",
            "Q": "0",
            "D": "0",

            "I": "1",
            "L": "1",

            "Z": "2",

            "S": "5",

            "B": "8",

        }

    # --------------------------------------------------

    @staticmethod
    def remove_noise(text):

        text = text.upper()

        text = re.sub(
            r"[^A-Z0-9]",
            "",
            text
        )

        return text

    # --------------------------------------------------

    def correct_characters(self, text):

        if len(text) < 6:
            return text

        corrected = []

        for i, ch in enumerate(text):

            if i >= len(text) - 4:

                if ch in self.corrections:
                    corrected.append(
                        self.corrections[ch]
                    )
                else:
                    corrected.append(ch)

            else:

                corrected.append(ch)

        return "".join(corrected)

    # --------------------------------------------------

    def validate(self, plate):

        return bool(
            self.pattern.match(plate)
        )

    # --------------------------------------------------

    def process(self, text):

        text = self.remove_noise(text)

        text = self.correct_characters(text)

        valid = self.validate(text)

        return {

            "plate": text,

            "valid": valid

        }


# --------------------------------------------------
# Test
# --------------------------------------------------

if __name__ == "__main__":

    processor = PlatePostProcessor()

    samples = [

        "DL3CAB1234",

        "DL 3C AB 1234",

        "HR26DK90B7",

        "UP16AT65S3",

        "RJ14-XY-9981",

        "abc123",

        "MH12DE123O"

    ]

    print()

    for plate in samples:

        print(

            processor.process(plate)

        )