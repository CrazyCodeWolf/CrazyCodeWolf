"""Logging and MLflow helpers."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Dict, Iterable, Optional

import mlflow
from rich.logging import RichHandler


def configure_logging(level: str = "INFO", use_rich: bool = True) -> None:
    """Configure application logging."""
    logging_level = getattr(logging, level.upper(), logging.INFO)
    handlers = []
    if use_rich:
        handlers.append(RichHandler(rich_tracebacks=True))
    else:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )


def init_mlflow(tracking_uri: str, experiment_name: str) -> None:
    """Initialise MLflow tracking."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


@contextmanager
def mlflow_run(run_name: str, tags: Optional[Dict[str, str]] = None):
    """Context manager simplifying MLflow run lifecycle."""
    with mlflow.start_run(run_name=run_name, tags=tags):
        yield


def mlflow_log_params(params: Dict[str, str | float | int]) -> None:
    """Log dictionary of parameters to MLflow."""
    flat_params = {}
    for key, value in params.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                flat_params[f"{key}.{sub_key}"] = sub_value
        else:
            flat_params[key] = value
    mlflow.log_params(flat_params)


def mlflow_log_metrics(metrics: Dict[str, float], step: Optional[int] = None) -> None:
    """Log metrics to MLflow."""
    mlflow.log_metrics(metrics, step=step)


def mlflow_log_artifacts(paths: Iterable[str], artifact_path: Optional[str] = None) -> None:
    """Log local paths as MLflow artifacts."""
    for path in paths:
        mlflow.log_artifact(path, artifact_path=artifact_path)
