"""Train a YOLO11 plate detector."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any
from datetime import datetime
from contextlib import suppress
import os
from anpr.logging_config import configure_logging
from anpr.mlflow_tracking import scalar_metrics

logger = logging.getLogger(__name__)


from omegaconf import OmegaConf
# override config from ENV
OmegaConf.register_new_resolver(
    "os.env", lambda key, default=None: os.getenv(key, default),
)

def log_epoch_metrics(trainer: Any) -> None:
    import mlflow
    metrics = scalar_metrics(trainer.metrics)
    if metrics:
        mlflow.log_metrics(metrics, step=int(trainer.epoch) + 1)

def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_config.yaml", 
                        help="configs/train_config.yaml")
    # parser.add_argument("--data", default="datasets/data.yaml")
    # parser.add_argument("--model", default="./models/yolo26n.pt")
    # parser.add_argument("--epochs", type=int, default=100)
    # parser.add_argument("--image-size", type=int, default=640)
    # parser.add_argument("--batch", type=int, default=16)
    # parser.add_argument("--device", default="0")
    # parser.add_argument("--project", default="runs")
    # parser.add_argument("--name", default="plate-yolo26")
    # parser.add_argument(
    #     "--tracking-uri",
    #     default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    # )
    # parser.add_argument(
    #     "--experiment-name",
    #     default=os.environ.get("MLFLOW_EXPERIMENT_NAME", "india-anpr"),
    # )
    now = datetime.now()
    formatted = now.strftime("%Y%m%d-%H%M%S")
    parser.add_argument("--mlflow-run-name", 
                        default=f"run-{formatted}",
                        help="run-yyyymmdd-hhmmss")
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

    logger.info(f"Using config: {args.config}")
    config = OmegaConf.load(args.config)
    
    # setup mlflow tracking
    logger.info(f"Starting mlflow tracking...")
    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    mlflow.set_experiment(config.mlflow.experiment_name)
    # start tracking with mlflow run
    with mlflow.start_run(run_name=args.mlflow_run_name) as active_run:
        logger.info(f"Saving parameters to mlflow")
        mlflow.log_artifact(args.config, artifact_path="config")
        mlflow.log_params(
            {
                "data": config.yolo.train.data,
                "model": config.yolo.model,
                "epochs": config.yolo.train.epochs,
                "image_size": config.yolo.train.imgsz,
                "batch": config.yolo.train.batch,
                "device": config.yolo.train.device,
                "project": config.mlflow.experiment_name,
                "name": args.mlflow_run_name,
            }
        )
        data_path = Path(config.yolo.train.data)
        if data_path.is_file():
            mlflow.log_artifact(str(data_path), artifact_path="config")

        logger.info(f"Init model")
        model = YOLO(config.yolo.model)
        # add metric callback
        model.add_callback("on_fit_epoch_end", log_epoch_metrics) 
        
        try:         
            # run training
            kwargs = dict(config.yolo.train)
            kwargs['project'] = config.mlflow.experiment_name
            kwargs['name'] = args.mlflow_run_name
            logger.info(f"Start training {kwargs}...") 
            training_results = model.train(**kwargs)
            logger.info("Training ended, OK")
        except Exception as e:
            logger.info("Training ended with error..")
            logger.exception(e)
        
        try:
            final_metrics = scalar_metrics(training_results.results_dict)
            if final_metrics:
                final_step = int(model.trainer.epoch) + 1
                mlflow.log_metrics(
                    {f"final/{name}": value for name, value in final_metrics.items()},
                    step=final_step,
                )
        except Exception as e:
            logger.exception(e)

        try:
            save_dir = Path(model.trainer.save_dir)
            results_csv = save_dir / "results.csv"
            if results_csv.is_file():
                mlflow.log_artifact(str(results_csv), artifact_path="training")
        except Exception as e:
            logger.exception(e)

        try:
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
        except Exception as e:
            logger.exception(e)


if __name__ == "__main__":
    main()
