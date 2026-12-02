"""Inference pipeline with optional EasyOCR and Ultralytics backends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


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
                ocr_output = self.ocr.readtext(
                    __import__("numpy").array(crop),
                    detail=1,
                )
                if not ocr_output:
                    continue
                text, confidence = max(
                    ((text, float(score)) for _, text, score in ocr_output),
                    key=lambda item: item[1],
                )
                results.append(PlateResult(text, confidence, (x1, y1, x2, y2)))
        return results
