"""
Urban Pulse v2
OCR Engine

Responsibilities
----------------
• Read cropped license plates
• EasyOCR inference
• Confidence filtering
• Automatic CPU/GPU selection
• Plate post-processing

Author : Urban Pulse v2
"""

from __future__ import annotations

import torch

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    easyocr = None
    EASYOCR_AVAILABLE = False

from backend_v2.anpr.postprocess import PlatePostProcessor


class OCREngine:

    def __init__(
        self,
        languages=None,
        confidence_threshold=0.40,
    ):

        if languages is None:
            languages = ["en"]

        self.device = torch.cuda.is_available()
        self.processor = PlatePostProcessor()
        self.threshold = confidence_threshold

        if EASYOCR_AVAILABLE:
            print(
                f"[OCR] EasyOCR running on {'GPU' if self.device else 'CPU'}"
            )
            self.reader = easyocr.Reader(
                languages,
                gpu=self.device,
            )
        else:
            print("[OCR] EasyOCR not installed. OCR recognition will be disabled.")
            self.reader = None

    # --------------------------------------------------

    def recognize(self, image):

        """
        Parameters
        ----------
        image : cropped license plate

        Returns
        -------
        {
            plate,
            confidence,
            valid
        }
        """

        if not self.reader:
            return {
                "plate": "",
                "confidence": 0.0,
                "valid": False
            }

        results = self.reader.readtext(image)

        if not results:

            return {

                "plate": "",

                "confidence": 0.0,

                "valid": False

            }

        best = max(
            results,
            key=lambda x: x[2]
        )

        text = best[1]

        confidence = float(best[2])

        if confidence < self.threshold:

            return {

                "plate": "",

                "confidence": confidence,

                "valid": False

            }

        processed = self.processor.process(text)

        return {

            "plate": processed["plate"],

            "confidence": round(confidence, 3),

            "valid": processed["valid"]

        }

    # --------------------------------------------------

    def recognize_batch(self, images):

        """
        OCR multiple cropped plates.
        """

        outputs = []

        for image in images:

            outputs.append(
                self.recognize(image)
            )

        return outputs


# --------------------------------------------------
# Test
# --------------------------------------------------

if __name__ == "__main__":

    import cv2
    from pathlib import Path

    sample = Path(
        "../../samples/plates/test.jpg"
    )

    if not sample.exists():

        print("Sample plate not found.")

        exit()

    image = cv2.imread(str(sample))

    engine = OCREngine()

    result = engine.recognize(image)

    print()

    print(result)