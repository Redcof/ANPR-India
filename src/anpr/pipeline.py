"""Inference pipeline with optional EasyOCR and Ultralytics backends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anpr.indian_plate_norm import IndianPlateNormalizer


@dataclass(frozen=True)
class PlateResult:
    """One OCR result and its source bounding box."""

    text: str
    confidence: float
    box: tuple[int, int, int, int]


class ANPRPipeline:
    """Detect plates and recognize text.

    Ultralytics and EasyOCR are imported lazily so the pipeline module remains
    usable on systems that only need dataset utilities.
    """

    def __init__(
        self,
        plate_model: str | Path,
        vehicle_model: str | Path = "yolo26n.pt",
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install ultralytics to run detection") from exc

        self.vehicle_detector = YOLO(str(vehicle_model))
        self.plate_detector = YOLO(str(plate_model))
        self.ocr: Any | None = None

    def load_ocr(self, languages: tuple[str, ...] = ("en",)) -> None:
        """Initialize EasyOCR once."""
        try:
            import easyocr
        except ImportError as exc:
            raise RuntimeError("Install easyocr to run recognition") from exc
        self.ocr = easyocr.Reader(list(languages), gpu=True)

    def handle_multiline(self, ocr_output):
        items = []
        for bbox, raw_text, score in ocr_output:
            xs = [pt[0] for pt in bbox]
            ys = [pt[1] for pt in bbox]
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)
            height = max(1.0, max(ys) - min(ys))
            items.append((str(raw_text), float(score), cx, cy, height))
        items.sort(key=lambda item: item[3])
        lines: list[list[tuple[str, float, float, float, float]]] = [[items[0]]]
        for item in items[1:]:
            line = lines[-1]
            line_cy = sum(x[3] for x in line) / len(line)
            line_h = sum(x[4] for x in line) / len(line)
            if abs(item[3] - line_cy) <= max(line_h * 0.6, 8.0):
                line.append(item)
            else:
                lines.append([item])
        parts: list[str] = []
        scores: list[float] = []
        for line in lines:
            line.sort(key=lambda item: item[2])
            for raw_text, score, _, _, _ in line:
                parts.append(raw_text)
                scores.append(score)
        text = "".join(parts)
        # normalize text based on indian states
        normalizer = IndianPlateNormalizer()
        text = normalizer.normalize(text)
        return text, scores

    def predict(self, image_path: str | Path) -> list[PlateResult]:
        """Run plate detection and OCR for an image."""
        if self.ocr is None:
            self.load_ocr()
        detections = self.plate_detector.predict(
            source=str(image_path),
            verbose=False,
        )
        results: list[PlateResult] = []
        for detection in detections:
            for box in detection.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                from PIL import Image

                with Image.open(image_path).convert("RGB") as image:
                    crop = image.crop((x1, y1, x2, y2))
                # run OCR extraction
                ocr_output = self.ocr.readtext(
                    __import__("numpy").array(crop),
                    detail=1,
                    paragraph=False,
                    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                )
                if not ocr_output:
                    continue
                # fixt 1-line 2-line text
                text, scores = self.handle_multiline(ocr_output)
                confidence = sum(scores) / len(scores) if scores else 0.0
                results.append(PlateResult(text, confidence, (x1, y1, x2, y2)))
        return results
