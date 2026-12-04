"""Helpers for tracking ANPR experiments with MLflow."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any
import logging

YOLO_RUN_KEY_TAG = "anpr.yolo_run_key"
logger = logging.getLogger(__name__)

def scalar_metrics(values: Mapping[str, object]) -> dict[str, float]:
    """Keep finite numeric values suitable for MLflow metrics."""
    return {
        str(name).replace("(", ":").replace(")", ""): float(value)
        for name, value in values.items()
        if isinstance(value, Real)
        and not isinstance(value, bool)
        and isfinite(float(value))
    }


def yolo_run_key(project: str | Path, run_dir: str | Path) -> str:
    """Return a run directory path relative to the configured YOLO project."""
    project_path = Path(project).resolve()
    run_path = Path(run_dir).resolve()
    logger.info(f"yolo_run_key\n{project_path}\n{run_path}")
    try:
        key = run_path.relative_to(project_path).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"YOLO run directory {run_path} is outside project {project_path}."
        ) from exc
    if key == ".":
        raise ValueError(f"YOLO run directory cannot be the project root: {run_path}")
    return key


def resolve_mlflow_run(
    client: Any,
    experiment_id: str,
    run_key: str,
    project_name: str,
    run_name: str,
) -> Any:
    """Find exactly one MLflow run by its YOLO path or the legacy run parameters."""
    matches = []
    page_token = None
    while True:
        page = client.search_runs(
            [experiment_id],
            max_results=1000,
            page_token=page_token,
        )
        for run in page:
            tags = run.data.tags
            params = run.data.params
            tagged_match = tags.get(YOLO_RUN_KEY_TAG) == run_key
            legacy_match = (
                run.info.run_name == run_name
                and params.get("project") == project_name
                and params.get("name") == run_name
            )
            if tagged_match or legacy_match:
                matches.append(run)
        page_token = getattr(page, "token", None)
        if not page_token:
            break

    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise LookupError(
            f"No MLflow run matches YOLO run {run_key!r} in experiment "
            f"{project_name!r}. Refusing to create a new run."
        )
    run_ids = ", ".join(run.info.run_id for run in matches)
    raise LookupError(
        f"Multiple MLflow runs match YOLO run {run_key!r}: {run_ids}. "
        "Resolve the duplicate runs before resuming or evaluating."
    )
