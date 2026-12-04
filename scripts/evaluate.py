"""Evaluate end-to-end OCR and append results to the matching MLflow run."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from uuid import uuid4

from omegaconf import OmegaConf

from anpr.dataset import load_split_manifests
from anpr.evaluation import evaluate_predictions, parse_prediction_payload
from anpr.logging_config import configure_logging
from anpr.mlflow_tracking import resolve_mlflow_run, scalar_metrics

logger = logging.getLogger(__name__)

OmegaConf.register_new_resolver(
    "os.env",
    lambda key, default=None: os.getenv(key, default),
    replace=True,
)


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


def _evaluation_metrics(report: Mapping[str, object]) -> dict[str, float]:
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
    layout_counts = report.get("layout_counts", {})
    if isinstance(layout_counts, Mapping):
        metrics.update(
            scalar_metrics(
                {f"layout_count/{name}": count for name, count in layout_counts.items()}
            )
        )
    per_layout_metrics = report.get("per_layout_metrics", {})
    if isinstance(per_layout_metrics, Mapping):
        for layout, layout_metrics in per_layout_metrics.items():
            if isinstance(layout_metrics, Mapping):
                metrics.update(
                    scalar_metrics(
                        {
                            f"per_layout/{layout}/{name}": value
                            for name, value in layout_metrics.items()
                        }
                    )
                )
    latency = report.get("latency_ms", {})
    if isinstance(latency, Mapping):
        for field, latency_metrics in latency.items():
            if isinstance(latency_metrics, Mapping):
                metrics.update(
                    scalar_metrics(
                        {
                            f"latency_ms/{field.removesuffix('_ms')}/{name}": value
                            for name, value in latency_metrics.items()
                        }
                    )
                )
        total_latency = latency.get("total_ms")
        if isinstance(total_latency, Mapping):
            metrics.update(
                scalar_metrics(
                    {
                        f"latency_ms/{name}": total_latency[name]
                        for name in ("mean", "p50", "p95", "p99")
                        if name in total_latency
                    }
                )
            )
    frame_latency = report.get("frame_latency_ms")
    if isinstance(frame_latency, Mapping):
        metrics.update(scalar_metrics(frame_latency))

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
    fiftyone = report.get("fiftyone")
    if isinstance(fiftyone, Mapping):
        metrics.update(
            scalar_metrics(
                {f"fiftyone/{name}": value for name, value in fiftyone.items()}
            )
        )
    return metrics


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--predictions", type=Path, required=True)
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
        "--fiftyone-dataset",
        default=None,
        help="Optional FiftyOne dataset name to attach predictions",
    )
    args = parser.parse_args()

    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise SystemExit(
            "MLflow is required for experiment tracking. "
            "Install requirements: pip install -r requirements.txt"
        ) from exc

    config = OmegaConf.load(args.config)
    project_name = str(config.yolo.project)
    predictions_payload = json.loads(args.predictions.read_text(encoding="utf-8"))
    predictions, metadata = parse_prediction_payload(predictions_payload)
    run_key = metadata.get("yolo_run_key") or _prediction_metadata(
        predictions,
        "yolo_run_key",
    )
    if not isinstance(run_key, str) or not run_key:
        raise ValueError(
            "Predictions do not identify their YOLO run. Regenerate them with "
            "scripts/predict.py; evaluation will not create a separate MLflow run."
        )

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
    report["model_version"] = (
        args.model_version
        or metadata.get("model_version")
        or _prediction_metadata(predictions, "model_version", "model")
    )
    report["engine_version"] = (
        args.engine_version
        or metadata.get("engine_version")
        or _prediction_metadata(predictions, "engine_version")
    )
    confidence_threshold = metadata.get("confidence_threshold")
    if confidence_threshold is None:
        confidence_threshold = _prediction_metadata(
            predictions,
            "confidence_threshold",
        )
    report["confidence_threshold"] = (
        args.confidence_threshold
        if args.confidence_threshold is not None
        else confidence_threshold
    )
    report["iou_threshold"] = args.iou_threshold
    report["yolo_run_key"] = run_key

    if args.fiftyone_dataset:
        from anpr.fiftyone_bridge import add_prediction_results

        report["fiftyone"] = add_prediction_results(
            args.fiftyone_dataset,
            args.predictions,
        )

    mlflow.set_tracking_uri(str(config.mlflow.tracking_uri))
    client = MlflowClient()
    experiment = client.get_experiment_by_name(project_name)
    if experiment is None:
        raise LookupError(
            f"MLflow experiment {project_name!r} does not exist. "
            "Train a model with this config before evaluating."
        )
    run_name = metadata.get("run_name")
    if not isinstance(run_name, str) or not run_name:
        run_name = Path(run_key).name
    active_run = resolve_mlflow_run(
        client,
        str(experiment.experiment_id),
        run_key,
        project_name,
        run_name,
    )

    evaluation_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
    report["evaluation_id"] = evaluation_id
    report["mlflow_run_name"] = active_run.info.run_name
    report["mlflow_run_id"] = active_run.info.run_id
    report["mlflow_experiment"] = project_name

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    metrics = _evaluation_metrics(report)
    engine_key = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        str(report["engine_version"] or "unknown"),
    )
    namespaced_metrics = {
        f"evaluation/{engine_key}/{name}": value for name, value in metrics.items()
    }
    with mlflow.start_run(run_id=active_run.info.run_id):
        mlflow.set_tag("anpr.latest_evaluation_id", evaluation_id)
        mlflow.set_tag(
            f"anpr.evaluation.{evaluation_id}.engine",
            engine_key,
        )
        if namespaced_metrics:
            mlflow.log_metrics(namespaced_metrics, step=int(time.time()))
        mlflow.log_artifact(
            str(args.output),
            artifact_path=f"evaluations/{evaluation_id}",
        )

    logger.info(
        "Evaluation appended to MLflow run %s (%s)",
        active_run.info.run_name,
        active_run.info.run_id,
    )
    logger.info("Evaluation report:\n%s", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
