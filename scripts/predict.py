"""Run plate detection and OCR on a manifest split."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

from tqdm.auto import tqdm

from anpr.dataset import SPLIT_NAMES, load_split_manifests
from anpr.logging_config import configure_logging
from anpr.pipeline import ANPRPipeline

logger = logging.getLogger(__name__)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/license_plate_detector.pt"),
        help="Trained YOLO checkpoint (.pt) or TensorRT engine (.engine)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("datasets/manifests"),
    )
    parser.add_argument(
        "--split",
        choices=(*SPLIT_NAMES, "all"),
        default="test",
    )
    parser.add_argument(
        "--device", default="0", help="Ultralytics device, e.g. 0 or cpu"
    )
    parser.add_argument("--ocr-device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--show", action="store_true", help="Show plate crop windows")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/predictions.json"),
    )
    parser.add_argument("--model-version", default=None)
    parser.add_argument("--engine-version", default=None)
    args = parser.parse_args()

    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")
    if not args.model.is_file():
        raise FileNotFoundError(f"Model or engine not found: {args.model}")

    data_dir = args.data_dir.resolve()
    # loading data
    logger.info(f"Loading data-splits form manifest: '{args.manifest_dir}'...")
    splits = load_split_manifests(args.manifest_dir, args.data_dir)
    records = (
        [record for split in SPLIT_NAMES for record in splits[split]]
        if args.split == "all"
        else splits[args.split]
    )
    logger.info(f"Loading end-to-end pipeline...")
    pipeline = ANPRPipeline(plate_model=args.model)
    pipeline.load_ocr(gpu=args.ocr_device == "gpu")
    model_version = args.model_version or args.model.stem
    engine_version = args.engine_version

    predictions: list[dict[str, object]] = []
    logger.info(f"Prediction inprogress...")
    for record in tqdm(records, desc=f"Predicting {args.split}", unit="image"):
        start = perf_counter()
        results = pipeline.predict(
            record.image_path,
            confidence_threshold=args.confidence,
            device=args.device,
            show=args.show,
        )
        frame_total_ms = (perf_counter() - start) * 1000
        image_path = record.image_path.resolve().relative_to(data_dir).as_posix()
        for result in results:
            predictions.append(
                {
                    "image": image_path,
                    "text": result.text,
                    "confidence": result.confidence,
                    "detection_score": result.detection_score,
                    "box": list(result.box),
                    "frame_total_ms": frame_total_ms,
                    "confidence_threshold": args.confidence,
                    "model_version": model_version,
                    "engine_version": engine_version,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(predictions, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Wrote %d plate predictions from %d images to %s",
        len(predictions),
        len(records),
        args.output,
    )


if __name__ == "__main__":
    main()
