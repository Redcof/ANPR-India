"""Evaluate normalized OCR accuracy against source plate strings."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import Counter
from pathlib import Path

from tqdm.auto import tqdm

from anpr.dataset import load_split_manifests
from anpr.evaluation import character_accuracy, normalize_plate
from anpr.logging_config import configure_logging
from anpr.mlflow_tracking import scalar_metrics

logger = logging.getLogger(__name__)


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

    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    test_records = load_split_manifests(
        args.manifest_dir,
        args.data_dir,
    )["test"]
    expected_by_image = {}
    for record in tqdm(
        test_records,
        desc="Indexing test labels",
        unit="image",
    ):
        expected_by_image.setdefault(record.image_path.name, []).append(
            record.plate_text
        )

    exact = 0
    character_scores = []
    layout_results = Counter()
    for prediction in tqdm(
        predictions,
        desc="Evaluating predictions",
        unit="prediction",
    ):
        image_name = Path(prediction["image"]).name
        expected_values = expected_by_image.get(image_name, [])
        predicted = prediction["text"]
        if not expected_values:
            continue
        expected = expected_values[0]
        exact += normalize_plate(expected) == normalize_plate(predicted)
        character_scores.append(character_accuracy(expected, predicted))
        layout_results[prediction.get("layout", "unknown")] += 1

    count = len(character_scores)
    report = {
        "count": count,
        "exact_match_accuracy": exact / count if count else 0.0,
        "mean_character_accuracy": sum(character_scores) / count if count else 0.0,
        "layout_counts": dict(layout_results),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.fiftyone_dataset:
        from anpr.fiftyone_bridge import add_prediction_results

        fiftyone_metrics = add_prediction_results(
            args.fiftyone_dataset,
            args.predictions,
        )
        report["fiftyone"] = fiftyone_metrics
        args.output.write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )

    with mlflow.start_run(run_name=args.run_name) as active_run:
        mlflow.log_params(
            {
                "stage": "evaluation",
                "manifest_dir": str(args.manifest_dir),
                "predictions_file": args.predictions.name,
                "fiftyone_dataset": args.fiftyone_dataset or "disabled",
            }
        )
        metrics = scalar_metrics(
            {
                "count": report["count"],
                "exact_match_accuracy": report["exact_match_accuracy"],
                "mean_character_accuracy": report["mean_character_accuracy"],
            }
        )
        metrics.update(
            scalar_metrics(
                {
                    f"layout_count/{name}": count
                    for name, count in report["layout_counts"].items()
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
