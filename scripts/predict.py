"""Run plate detection and OCR on a manifest split."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter

from omegaconf import OmegaConf
from tqdm.auto import tqdm

from anpr.dataset import SPLIT_NAMES, load_split_manifests
from anpr.logging_config import configure_logging
from anpr.mlflow_tracking import yolo_run_key
from anpr.pipeline import ANPRPipeline

logger = logging.getLogger(__name__)

OmegaConf.register_new_resolver(
    "os.env",
    lambda key, default=None: os.getenv(key, default),
    replace=True,
)


def _prediction_run_identity(
    model_path: Path,
    project: str | Path,
    detector: object,
) -> tuple[str, str]:
    candidates: list[Path] = []
    resolved_model = model_path.resolve()
    if resolved_model.parent.name == "weights":
        candidates.append(resolved_model.parent.parent)

    overrides = getattr(detector, "overrides", {})
    if isinstance(overrides, Mapping):
        save_dir = overrides.get("save_dir")
        if save_dir:
            candidates.append(Path(str(save_dir)))
        run_name = overrides.get("name")
        run_project = overrides.get("project")
        if run_name and run_project:
            candidates.append(Path(str(run_project)) / str(run_name))

    for candidate in candidates:
        try:
            return yolo_run_key(project, candidate), candidate.name
        except ValueError:
            continue
    raise ValueError(
        "Cannot identify the YOLO training run for this model. Use its checkpoint "
        "or TensorRT engine from <yolo.project>/<run>/weights/, or a checkpoint "
        "that retains its YOLO training metadata."
    )


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Trained YOLO checkpoint (.pt) or TensorRT engine (.engine)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train_config.yaml"),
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

    config = OmegaConf.load(args.config)
    project_name = str(config.yolo.project)
    yolo_run = Path("runs/detect")
    project = yolo_run / Path(project_name)
    data_dir = args.data_dir.resolve()
    # loading data
    logger.info(f"Loading data-splits form manifest: '{args.manifest_dir}'...")
    splits = load_split_manifests(args.manifest_dir, args.data_dir)
    records = (
        [record for split in SPLIT_NAMES for record in splits[split]]
        if args.split == "all"
        else splits[args.split]
    )
    logger.info("Loading end-to-end pipeline...")
    pipeline = ANPRPipeline(plate_model=args.model)
    pipeline.load_ocr(gpu=args.ocr_device == "gpu")

    run_key, run_name = _prediction_run_identity(
        args.model,
        project,
        pipeline.plate_detector,
    )
    model_version = args.model_version or args.model.stem
    engine_version = args.engine_version

    predictions: list[dict[str, object]] = []
    logger.info("Prediction inprogress...")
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
    payload = {
        "metadata": {
            "yolo_run_key": run_key,
            "run_name": run_name,
            "model_version": model_version,
            "engine_version": engine_version,
            "confidence_threshold": args.confidence,
        },
        "predictions": predictions,
    }
    args.output.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Wrote %d plate predictions from %d images to %s",
        len(predictions),
        len(records),
        args.output,
    )


if __name__ == "__main__":
    main()
