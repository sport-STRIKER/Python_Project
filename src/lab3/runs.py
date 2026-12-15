"""Ссылки на run артефактов: локальный JSON fallback и реальный MLflow."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Protocol


class RunRecorder(Protocol):
    def start_run(self, job_id: str, params: dict[str, Any]) -> str | None: ...

    def finish_run(
        self,
        run_ref: str | None,
        *,
        status: str,
        report: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None: ...


class NoopRunRecorder:
    """Не создаёт артефактов; используется в unit-тестах."""

    def start_run(self, job_id: str, params: dict[str, Any]) -> str | None:
        return None

    def finish_run(
        self,
        run_ref: str | None,
        *,
        status: str,
        report: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        return None


class LocalJsonRunRecorder:
    """Локальный JSON fallback, а НЕ MLflow run.

    Ссылка ``local://<path>`` хранится в job и явно отличается от
    ``mlflow://<run_id>``. Это отдельный журнал без внешнего tracking-сервера;
    настоящие MLflow runs создаёт только ``MlflowRunRecorder``.
    """

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)

    def start_run(self, job_id: str, params: dict[str, Any]) -> str | None:
        run_dir = self._root / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / "run.json"
        path.write_text(
            json.dumps(
                {"job_id": job_id, "params": params, "status": "running"},
                ensure_ascii=False,
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        return f"local://{path.resolve()}"

    def finish_run(
        self,
        run_ref: str | None,
        *,
        status: str,
        report: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        if not run_ref or not run_ref.startswith("local://"):
            return
        path = Path(run_ref[len("local://") :])
        if not path.exists():
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["status"] = status
        payload["report"] = report
        payload["error"] = error
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )


class MlflowRunRecorder:
    """Адаптер MLflow с управлением каждым run по явному ``run_id``.

    Используется ``MlflowClient`` (``create_run`` / ``log_param`` /
    ``log_dict`` / ``set_tag`` / ``set_terminated``), а не глобальный
    ``mlflow.start_run``/``end_run``. Поэтому несколько job могут выполняться
    одновременно и завершаться в любом порядке без общего active run.
    """

    _TERMINATED_STATUS = {
        "succeeded": "FINISHED",
        "failed": "FAILED",
        "timed_out": "FAILED",
        "cancelled": "KILLED",
    }

    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str = "lab3-jobs",
        *,
        artifact_location: str | None = None,
    ) -> None:
        import mlflow

        self._client = mlflow.tracking.MlflowClient(
            tracking_uri=tracking_uri
        )
        self._tracking_uri = tracking_uri
        self._experiment_name = experiment_name
        if artifact_location is None and tracking_uri.startswith("sqlite:///"):
            db_path = Path(tracking_uri[len("sqlite:///") :])
            artifact_location = (db_path.parent / "mlartifacts").resolve().as_uri()
        self._artifact_location = artifact_location
        self._experiment_id: str | None = None
        self._lock = threading.Lock()

    def _get_experiment_id(self) -> str:
        with self._lock:
            if self._experiment_id is not None:
                return self._experiment_id
            experiment = self._client.get_experiment_by_name(
                self._experiment_name
            )
            if experiment is None:
                self._experiment_id = self._client.create_experiment(
                    self._experiment_name,
                    artifact_location=self._artifact_location,
                )
            else:
                self._experiment_id = experiment.experiment_id
            return self._experiment_id

    @staticmethod
    def _param_value(value: Any) -> str | int | float:
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (str, int, float)):
            return value
        return str(value)

    def start_run(self, job_id: str, params: dict[str, Any]) -> str | None:
        run = self._client.create_run(
            experiment_id=self._get_experiment_id(),
            run_name=job_id,
            tags={"job_id": job_id, "status": "running"},
        )
        run_id = run.info.run_id
        for key, value in params.items():
            if value is None:
                continue
            self._client.log_param(
                run_id,
                str(key),
                self._param_value(value),
                synchronous=True,
            )
        return f"mlflow://{run_id}"

    def finish_run(
        self,
        run_ref: str | None,
        *,
        status: str,
        report: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        if not run_ref or not run_ref.startswith("mlflow://"):
            return
        run_id = run_ref[len("mlflow://") :]
        self._client.set_tag(
            run_id, "status", status, synchronous=True
        )
        if error is not None:
            self._client.set_tag(
                run_id, "error", error, synchronous=True
            )
        if report is not None:
            self._client.log_dict(run_id, report, "report.json")
        mlflow_status = self._TERMINATED_STATUS.get(status, "FINISHED")
        self._client.set_terminated(
            run_id,
            status=mlflow_status,
            end_time=int(time.time() * 1000),
        )


__all__ = [
    "LocalJsonRunRecorder",
    "MlflowRunRecorder",
    "NoopRunRecorder",
    "RunRecorder",
]
