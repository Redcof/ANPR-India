"""Train a YOLO11 plate detector."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any
from datetime import datetime

from anpr.logging_config import configure_logging
from anpr.mlflow_tracking import scalar_metrics

logger = logging.getLogger(__name__)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="datasets/data.yaml")
    parser.add_argument("--model", default="./models/yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="plate-yolo26")
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    parser.add_argument(
        "--experiment-name",
        default=os.environ.get("MLFLOW_EXPERIMENT_NAME", "india-anpr"),
    )
    now = datetime.now()
    formatted = now.strftime("%Y%m%d-%H%M%S")
    parser.add_argument("--run-name", default=f"run-{formatted}")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Install requirements: pip install -r requirements.txt"
        ) from exc

    try:
        import mlflow
    except ImportError as exc:
        raise SystemExit(
            "MLflow is required for experiment tracking. "
            "Install requirements: pip install -r requirements.txt"
        ) from exc

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)
    with mlflow.start_run(run_name=args.run_name) as active_run:
        mlflow.log_params(
            {
                "data": args.data,
                "model": args.model,
                "epochs": args.epochs,
                "image_size": args.image_size,
                "batch": args.batch,
                "device": args.device,
                "project": args.project,
                "name": args.name,
            }
        )
        data_path = Path(args.data)
        if data_path.is_file():
            mlflow.log_artifact(str(data_path), artifact_path="config")

        model = YOLO(args.model)

        def log_epoch_metrics(trainer: Any) -> None:
            metrics = scalar_metrics(trainer.metrics)
            if metrics:
                mlflow.log_metrics(metrics, step=int(trainer.epoch) + 1)

        model.add_callback("on_fit_epoch_end", log_epoch_metrics)
        training_results = model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.image_size,
            batch=args.batch,
            device=args.device,
            project=args.project,
            name=args.name,
        )

        final_metrics = scalar_metrics(training_results.results_dict)
        if final_metrics:
            final_step = int(model.trainer.epoch) + 1
            mlflow.log_metrics(
                {f"final/{name}": value for name, value in final_metrics.items()},
                step=final_step,
            )

        save_dir = Path(model.trainer.save_dir)
        results_csv = save_dir / "results.csv"
        if results_csv.is_file():
            mlflow.log_artifact(str(results_csv), artifact_path="training")

        best_checkpoint = Path(model.trainer.best)
        if not best_checkpoint.is_file():
            raise FileNotFoundError(
                f"Ultralytics did not produce the best checkpoint: {best_checkpoint}"
            )
        mlflow.log_artifact(str(best_checkpoint), artifact_path="weights")
        logger.info(
            "MLflow run %s logged; best checkpoint: %s",
            active_run.info.run_id,
            best_checkpoint,
        )


if __name__ == "__main__":
    main()
