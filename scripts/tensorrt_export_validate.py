"""Export a YOLO detector to TensorRT and validate the engine."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

from anpr.logging_config import configure_logging

logger = logging.getLogger(__name__)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/license_plate_detector.pt"),
    )
    parser.add_argument("--data", type=Path, default=Path("datasets/data.yaml"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--engine-version", default=None)
    parser.add_argument("--engine-output", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/tensorrt_validation_test.json"),
    )
    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {args.model}")
    if not args.data.is_file():
        raise FileNotFoundError(
            f"YOLO data config not found: {args.data}. "
            "Run scripts/export_yolo.py first."
        )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Install project dependencies with: uv pip install -r requirements.txt"
        ) from exc
    engine_output = args.engine_output

    half = args.precision == "fp16"
    checkpoint = YOLO(str(args.model))
    if not engine_output.exists():
        # create engine file if not exists
        engine_path = Path(
            checkpoint.export(
                format="engine",
                imgsz=args.imgsz,
                batch=args.batch,
                half=half,
                device=args.device,
            )
        )
    else:
        # reuse if exists
        engine_path = engine_output
    if args.engine_output is not None:
        engine_output = args.engine_output
        if engine_output.exists() and engine_output.resolve() != engine_path.resolve():
            raise FileExistsError(f"Refusing to overwrite engine: {engine_output}")
        if engine_output.resolve() != engine_path.resolve():
            engine_output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(engine_path), str(engine_output))
        engine_path = engine_output

    # load engine file
    engine = YOLO(str(engine_path))
    # perform prediction
    metrics = engine.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        half=half,
        device=args.device,
        plots=True,
    )
    report = {
        "checkpoint": str(args.model),
        "engine": str(engine_path),
        "data": str(args.data),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "precision": args.precision,
        "engine_version": args.engine_version,
        "metrics": {name: float(value) for name, value in metrics.results_dict.items()},
        "speed_ms_per_image": {
            name: float(value) for name, value in metrics.speed.items()
        },
        "results_dir": str(metrics.save_dir),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("TensorRT engine: %s", engine_path)
    logger.info("Validation report: %s", args.output)
    logger.info("Validation metrics: %s", json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
