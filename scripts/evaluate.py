"""Evaluate normalized OCR accuracy against source plate strings."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from anpr.dataset import load_split_manifests
from anpr.evaluation import evaluate_predictions
from anpr.logging_config import configure_logging
from anpr.mlflow_tracking import scalar_metrics

logger = logging.getLogger(__name__)


def _prediction_metadata(
    predictions: Sequence[Mapping[str, object]],
    *keys: str,
) -> object | None:
    values: dict[str, object] = {}
    for prediction in predictions:
        for key in keys:
            value = prediction.get(key)
            if value is not None and value != "":
                values[str(value)] = value
                break

    if len(values) > 1:
        logger.warning("Predictions contain inconsistent metadata for %s", keys[0])
        return "multiple"
    return next(iter(values.values()), None)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("datasets/manifests"),
    )
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/evaluation.json"))
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="Minimum IoU used to associate predicted boxes with ground truth",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=None,
        help="Record the inference confidence threshold used to create predictions",
    )
    parser.add_argument("--model-version", default=None)
    parser.add_argument("--engine-version", default=None)
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    parser.add_argument(
        "--experiment-name",
        default=os.environ.get("MLFLOW_EXPERIMENT_NAME", "india-anpr"),
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--fiftyone-dataset",
        default=None,
        help="Optional FiftyOne dataset name to attach predictions",
    )
    args = parser.parse_args()

    if args.predictions is None:
        raise SystemExit("--predictions is required")

    try:
        import mlflow
    except ImportError as exc:
        raise SystemExit(
            "MLflow is required for experiment tracking. "
            "Install requirements: pip install -r requirements.txt"
        ) from exc

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    predictions_data = json.loads(args.predictions.read_text(encoding="utf-8"))
    if not isinstance(predictions_data, list) or any(
        not isinstance(prediction, dict) for prediction in predictions_data
    ):
        raise ValueError("Predictions JSON must be a list of prediction objects")
    predictions: list[dict[str, object]] = predictions_data
    test_records = load_split_manifests(
        args.manifest_dir,
        args.data_dir,
    )["test"]
    report = evaluate_predictions(
        test_records,
        predictions,
        args.data_dir,
        iou_threshold=args.iou_threshold,
    )
    report["model_version"] = args.model_version or _prediction_metadata(
        predictions,
        "model_version",
        "model",
    )
    report["engine_version"] = args.engine_version or _prediction_metadata(
        predictions,
        "engine_version",
    )
    report["confidence_threshold"] = (
        args.confidence_threshold
        if args.confidence_threshold is not None
        else _prediction_metadata(predictions, "confidence_threshold")
    )
    report["iou_threshold"] = args.iou_threshold

    if args.fiftyone_dataset:
        from anpr.fiftyone_bridge import add_prediction_results

        report["fiftyone"] = add_prediction_results(
            args.fiftyone_dataset,
            args.predictions,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    with mlflow.start_run(run_name=args.run_name) as active_run:
        mlflow.log_params(
            {
                "stage": "evaluation",
                "manifest_dir": str(args.manifest_dir),
                "predictions_file": args.predictions.name,
                "fiftyone_dataset": args.fiftyone_dataset or "disabled",
                "model_version": str(report["model_version"] or "unspecified"),
                "engine_version": str(report["engine_version"] or "unspecified"),
                "confidence_threshold": (
                    str(report["confidence_threshold"])
                    if report["confidence_threshold"] is not None
                    else "unspecified"
                ),
                "iou_threshold": args.iou_threshold,
                "matching_method": report["matching_method"],
                "total_test_samples": report["total_test_samples"],
            }
        )
        metric_names = (
            "count",
            "total_test_samples",
            "total_test_images",
            "evaluated_predictions",
            "ocr_reads",
            "missed_detections",
            "no_reads",
            "missed_or_no_read_count",
            "unmatched_predictions",
            "false_positive_count",
            "exact_match_accuracy",
            "raw_exact_match_accuracy",
            "mean_character_accuracy",
            "character_error_rate",
            "ambiguous_prediction_paths",
            "validated_text_count",
            "validated_exact_match_accuracy",
        )
        metrics = scalar_metrics(
            {name: report[name] for name in metric_names if name in report}
        )
        metrics.update(
            scalar_metrics(
                {
                    f"layout_count/{name}": count
                    for name, count in report["layout_counts"].items()
                }
            )
        )
        for layout, layout_metrics in report["per_layout_metrics"].items():
            metrics.update(
                scalar_metrics(
                    {
                        f"per_layout/{layout}/{name}": value
                        for name, value in layout_metrics.items()
                    }
                )
            )
        for field, latency_metrics in report.get("latency_ms", {}).items():
            metrics.update(
                scalar_metrics(
                    {
                        f"latency_ms/{field.removesuffix('_ms')}/{name}": value
                        for name, value in latency_metrics.items()
                    }
                )
            )
        total_latency = report.get("latency_ms", {}).get("total_ms")
        if total_latency:
            metrics.update(
                scalar_metrics(
                    {
                        f"latency_ms/{name}": total_latency[name]
                        for name in ("mean", "p50", "p95", "p99")
                    }
                )
            )
        frame_latency = report.get("frame_latency_ms")
        if frame_latency:
            metrics.update(
                scalar_metrics(
                    {
                        f"frame_latency_ms/{name}": value
                        for name, value in frame_latency.items()
                    }
                )
            )
        metrics.update(
            scalar_metrics(
                {
                    name: report[name]
                    for name in (
                        "throughput_fps",
                        "throughput_predictions_per_second",
                    )
                    if name in report
                }
            )
        )
        if "fiftyone" in report:
            metrics.update(
                scalar_metrics(
                    {
                        f"fiftyone/{name}": value
                        for name, value in report["fiftyone"].items()
                    }
                )
            )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(args.output), artifact_path="reports")
        logger.info("MLflow evaluation run %s logged", active_run.info.run_id)

    logger.info("Evaluation report:\n%s", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
