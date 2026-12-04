"""Inference pipeline with optional EasyOCR and Ultralytics backends."""

from __future__ import annotations

import logging
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

import anpr.indian_plate_norm as inpn

# Heuristic tunables - verify on your own data.
MIN_HEIGHT_RATIO = (
    0.5  # drop boxes shorter than this x tallest box (e.g. HSRP "IND" mark)
)
LINE_GAP_RATIO = 0.6  # same line if |cy - line_cy| <= ratio x mean line height

_ALLOWLIST = string.ascii_uppercase + string.digits

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class PlateResult:
    """One OCR result and its source bounding box."""

    text: str
    confidence: float
    box: tuple[int, int, int, int]
    detection_score: float = 0.0


class ANPRPipeline:
    """Detect plates and recognize text.

    Ultralytics and EasyOCR are imported lazily so the pipeline module remains
    usable on systems that only need dataset utilities.
    """

    def __init__(
        self,
        plate_model: str | Path = "models/license_plate_detector.pt",
        vehicle_model: str | Path = "yolo26n.pt",
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install ultralytics to run detection") from exc

        # logger.info(f"Loading vehicle-detector model: '{str(vehicle_model)}'...")
        # self.vehicle_detector = YOLO(str(vehicle_model))  # NOTE: unused in this class
        logger.info(f"Loading plate-detector model: '{str(plate_model)}'...")
        self.plate_detector = YOLO(str(plate_model))
        self.ocr: Any | None = None

    def load_ocr(self, languages: tuple[str, ...] = ("en",), gpu: bool = True) -> None:
        """Initialize EasyOCR once."""
        try:
            import easyocr
        except ImportError as exc:
            raise RuntimeError("Install easyocr to run recognition") from exc
        logger.info(f"Loading OCR model...")
        self.ocr = easyocr.Reader(list(languages), gpu=gpu)
        logger.info(f"Loaded, OCR model.")

    def handle_multiline(self, ocr_output) -> tuple[str, list[float]]:
        """Merge OCR boxes into one plate string (1-line or 2-line).

        Order: top line first, left to right inside a line.
        Returns (normalized_text, per-character scores).
        """
        items: list[tuple[str, float, float, float, float]] = []
        for bbox, raw_text, score in ocr_output:
            xs = [pt[0] for pt in bbox]
            ys = [pt[1] for pt in bbox]
            items.append(
                (
                    str(raw_text),
                    float(score),
                    sum(xs) / len(xs),
                    sum(ys) / len(ys),
                    max(1.0, max(ys) - min(ys)),
                )
            )
        if not items:
            return "", []

        # Drop small marks (e.g. "IND") that would be glued onto the plate text.
        tallest = max(item[4] for item in items)
        items = [it for it in items if it[4] >= MIN_HEIGHT_RATIO * tallest]
        items.sort(key=lambda it: it[3])

        lines: list[list[tuple[str, float, float, float, float]]] = [[items[0]]]
        for item in items[1:]:
            line = lines[-1]
            line_cy = sum(x[3] for x in line) / len(line)
            line_h = sum(x[4] for x in line) / len(line)
            if abs(item[3] - line_cy) <= LINE_GAP_RATIO * line_h:
                line.append(item)
            else:
                lines.append([item])

        parts: list[str] = []
        scores: list[float] = []
        for line in lines:
            line.sort(key=lambda it: it[2])
            for raw_text, score, *_ in line:
                parts.append(raw_text)
                # One score per character, so the mean is length-weighted.
                scores.extend([score] * max(1, len(raw_text)))

        return inpn.normalize("".join(parts)), scores

    def ocr_text(self, crop) -> tuple[str, float] | None:
        ocr_output = self.ocr.readtext(
            crop,
            detail=1,
            paragraph=False,
            allowlist=_ALLOWLIST,
        )
        if not ocr_output:
            return None
        text, scores = self.handle_multiline(ocr_output)
        if not text:
            return None
        confidence = sum(scores) / len(scores) if scores else 0.0
        return text, confidence

    def predict(
        self,
        image_path: str | Path,
        *,
        confidence_threshold: float = 0.25,
        device: str | int | None = None,
        show: bool = False,
    ) -> list[PlateResult]:
        """Run plate detection and OCR for an image."""
        if self.ocr is None:
            self.load_ocr()
        results: list[PlateResult] = []
        for detection in self.plate_detector.predict(
            source=str(image_path),
            verbose=False,
            conf=confidence_threshold,
            device=device,
        ):
            # Reuse the array Ultralytics already decoded: no second decode, and
            # box coordinates are guaranteed to match this exact array.
            image = detection.orig_img
            height, width = image.shape[:2]
            for box in detection.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = image[y1:y2, x1:x2].copy()
                # convert to binary
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
                if show:
                    cv2.imshow("crop", crop)
                    cv2.imshow("gray", gray)
                    cv2.imshow("binary", binary)
                    cv2.waitKey(1)
                # extract text
                ocr_result = self.ocr_text(binary)
                text, confidence = ocr_result if ocr_result is not None else ("", 0.0)
                results.append(
                    PlateResult(
                        text,
                        confidence,
                        (x1, y1, x2, y2),
                        float(box.conf[0].item()),
                    )
                )
        return results


if __name__ == "__main__":
    p = ANPRPipeline()
    import fiftyone as fo

    # Load dataset
    dataset = fo.load_dataset("india_anpr")

    # Access sample by ID (using the string ID or ObjectId)
    sample = dataset["6b1039e74ead58e158469e75"]
    print(sample.filepath)

    r = p.predict(sample.filepath, show=True)
    print(sample.plate_text, r)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.destroyAllWindows()

    """
    rgb
    TS09EB1458 [PlateResult(text='TS09EBI4587', confidence=0.5984546219767498, box=(101, 242, 244, 322))]
    binary
    TS09EB1458 [PlateResult(text='TS09EB1458', confidence=0.9863920779255135, box=(101, 242, 244, 322))]]
    inv-binary
    TS09EB1458 [PlateResult(text='TS09EBI4581', confidence=0.7055730558587258, box=(101, 242, 244, 322))]
    """
