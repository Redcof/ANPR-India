"""Train a YOLO plate detector and track the same run in MLflow."""

from __future__ import annotations

import argparse
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from anpr.logging_config import configure_logging
from anpr.mlflow_tracking import resolve_mlflow_run, scalar_metrics, yolo_run_key

logger = logging.getLogger(__name__)

OmegaConf.register_new_resolver(
    "os.env",
    lambda key, default=None: os.getenv(key, default),
    replace=True,
)


def log_epoch_metrics(trainer: Any) -> None:
    import mlflow

    metrics = scalar_metrics(trainer.metrics)
    if trainer.lr:
        metrics.update(scalar_metrics(trainer.lr))
    if trainer.tloss is not None:
        metrics.update(
            scalar_metrics(trainer.label_loss_items(trainer.tloss, prefix="train"))
        )
    if metrics:
        mlflow.log_metrics(metrics, step=int(trainer.epoch) + 1)


def _next_run_name(project: Path, client: Any, experiment_id: str) -> str:
    while True:
        run_name = datetime.now().strftime("run-%Y%m%d-%H%M%S")
        if (project / run_name).exists():
            time.sleep(1)
            continue
        page_token = None
        name_exists = False
        while True:
            page = client.search_runs(
                [experiment_id],
                max_results=1000,
                page_token=page_token,
            )
            if any(run.info.run_name == run_name for run in page):
                name_exists = True
                break
            page_token = getattr(page, "token", None)
            if not page_token:
                break
        if not name_exists:
            return run_name
        time.sleep(1)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_config.yaml")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Install requirements: pip install -r requirements.txt"
        ) from exc

    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise SystemExit(
            "MLflow is required for experiment tracking. "
            "Install requirements: pip install -r requirements.txt"
        ) from exc
    yolo_run = Path("runs/detect")
    config_path = Path(args.config)
    config = OmegaConf.load(config_path)
    project_name = str(config.yolo.project)
    project = yolo_run / Path(project_name)
    training_options = dict(config.yolo.train)
    resume_option = training_options.get("resume", False)
    is_resume = bool(resume_option) and not (
        isinstance(resume_option, str)
        and resume_option.strip().lower() in {"", "false", "no", "off", "0"}
    )

    tracking_uri = str(config.mlflow.tracking_uri)
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    if is_resume:
        experiment = client.get_experiment_by_name(project_name)
        if experiment is None:
            raise ValueError(
                f"Cannot resume: MLflow experiment {project_name!r} does not exist."
            )
    else:
        experiment = mlflow.set_experiment(project_name)
    experiment_id = str(experiment.experiment_id)

    run_name = training_options.get("name", "train") # = None if is_resume else _next_run_name(project, client, experiment_id)
    training_options.pop("project", None)
    training_options.pop("name", None)
    if not is_resume: # IMPORTANT: to resume trainng we must not provide project, name
        training_options["project"] = project_name
        training_options["name"] = run_name

    logger.info("Using config: %s", config_path)
    logger.info("Using YOLO project / MLflow experiment: %s", project_name)
    model = YOLO(str(config.yolo.model))
    logger.info(f"Model keys: {model.ckpt.keys()}")
    model.add_callback("on_fit_epoch_end", log_epoch_metrics)

    state: dict[str, Any] = {
        "run_id": None,
        "run_key": None,
        "training_completed": False,
    }

    def attach_mlflow_run(trainer: Any) -> None:
        # Keep this script the sole MLflow owner; Ultralytics autologs separately.
        for callbacks in trainer.callbacks.values():
            callbacks[:] = [
                callback
                for callback in callbacks
                if getattr(callback, "__module__", "")
                != "ultralytics.utils.callbacks.mlflow"
            ]

        mlflow.set_tracking_uri(tracking_uri)
        save_dir = Path(trainer.save_dir)
        key = yolo_run_key(project, save_dir)
        resolved_name = save_dir.name
        run_name = resolved_name

        if is_resume:
            from mlflow.tracking import MlflowClient as RunClient

            run_client = RunClient()
            existing_run = resolve_mlflow_run(
                run_client,
                experiment_id,
                key,
                project_name,
                resolved_name,
            )
            logger.info("Resume mlflow tracking...")
            mlflow.start_run(run_id=existing_run.info.run_id)
            state["run_id"] = existing_run.info.run_id
        else:
            # # ###########
            # if run_name is None:
            #     raise RuntimeError("Fresh training did not generate a YOLO run name.")
            # # state["run_id"] = run_name
                
            # # ###########
            # if run_name is None:
            #     raise RuntimeError("Fresh training did not generate a YOLO run name.")
            # if resolved_name != run_name:
            #     raise RuntimeError(
            #         f"YOLO selected run directory {save_dir}, expected "
            #         f"{project / run_name}. Refusing to split YOLO and MLflow runs."
            #     )
            # if state["run_id"] is None:
            #     raise RuntimeError("Fresh training has no pre-created MLflow run.")
            if mlflow.active_run() is None:
                logger.info("Start mlflow tracking...")
                mlflow.start_run(run_name=resolved_name)
                active = mlflow.active_run()
                state["run_id"] = active.info.run_id
            else:
                assert True, "No active run is possible till wel reach this place"
            
            mlflow.log_params(
                    {
                        "project": project_name,
                        "name": run_name,
                        "model": str(config.yolo.model),
                        "data": str(config.yolo.train.data),
                        "epochs": config.yolo.train.get("epochs", ""),
                        "image_size": config.yolo.train.get("imgsz", ""),
                        "batch": config.yolo.train.get("batch", ""),
                        "device": str(config.yolo.train.get("device", "")),
                    }
                )
            mlflow.log_artifact(str(config_path), artifact_path="config")
            data_path = Path(str(config.yolo.train.data))
            if data_path.is_file():
                mlflow.log_artifact(str(data_path), artifact_path="config")

        mlflow.set_tag("anpr.yolo_run_key", key)
        mlflow.set_tag("anpr.yolo_run_name", resolved_name)
        state["run_key"] = key
        logger.info(
            "Tracking YOLO run %s in MLflow run %s",
            key,
            state["run_id"],
        )

    def mark_training_complete(_trainer: Any) -> None:
        state["training_completed"] = True

    def fail_incomplete_run(_trainer: Any) -> None:
        if not state["training_completed"] and mlflow.active_run() is not None:
            mlflow.end_run(status="FAILED")
            logger.info("Mlflow tracking ends.")

    model.add_callback("on_pretrain_routine_start", attach_mlflow_run)
    model.add_callback("on_train_end", mark_training_complete)
    model.add_callback("teardown", fail_incomplete_run)

    try:
        # ####################################################################
        logger.info("Starting training with YOLO options: %s", training_options)
        training_results = model.train(**training_options)
        # ####################################################################  
              
        if state["run_id"] is None:
            run_dir = Path(model.trainer.save_dir)
            run_key = yolo_run_key(project_name, run_dir)
            existing_run = resolve_mlflow_run(
                client,
                experiment_id,
                run_key,
                project_name,
                run_dir.name,
            )
            logger.info("Resume mlflow tracking...")
            mlflow.start_run(run_id=existing_run.info.run_id)
            state["run_id"] = existing_run.info.run_id
        if not state["run_id"]:
            raise RuntimeError("YOLO training did not resolve an MLflow run.")
        if mlflow.active_run() is not None:
            mlflow.end_run(status="FINISHED")
            logger.info("Mlflow tracking ends.")
        logger.info("Resume mlflow tracking...")
        mlflow.start_run(run_id=state["run_id"])

        final_metrics = scalar_metrics(training_results.results_dict)
        if final_metrics:
            mlflow.log_metrics(
                {f"final/{name}": value for name, value in final_metrics.items()},
                step=int(model.trainer.epoch) + 1,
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
        mlflow.end_run(status="FINISHED")
        logger.info("Mlflow tracking ends.")
        logger.info(
            "Training complete; MLflow run %s, best checkpoint: %s",
            state["run_id"],
            best_checkpoint,
        )
    except Exception:
        if mlflow.active_run() is not None:
            mlflow.end_run(status="FAILED")
            logger.info("Mlflow tracking ends.")
        raise


if __name__ == "__main__":
    main()
