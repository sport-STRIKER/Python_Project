"""Логирование эксперимента в MLflow с локальным JSON-fallback."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .corpus import PairRecord
from .experiment import (
    ExperimentResult,
    run_experiment,
    run_experiment_from_path,
    write_experiment_artifacts,
)
from .generator import CORPUS_SEED


class Tracker(Protocol):
    kind: str

    def start_run(self, run_name: str) -> None: ...

    def log_param(self, key: str, value: object) -> None: ...

    def log_metric(self, key: str, value: float) -> None: ...

    def log_dict(self, data: Any, artifact_file: str) -> None: ...

    def log_artifact(self, path: str | Path) -> None: ...

    def end_run(self) -> None: ...


class LocalJsonTracker:
    """Fallback: те же параметры, метрики и артефакты в локальном каталоге."""

    kind = "local-json"

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._run_dir: Path | None = None
        self._params: dict[str, object] = {}
        self._metrics: dict[str, float] = {}

    @property
    def run_dir(self) -> Path | None:
        return self._run_dir

    def start_run(self, run_name: str) -> None:
        self._run_dir = self._root / run_name
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._params = {}
        self._metrics = {}

    def _require_run(self) -> Path:
        if self._run_dir is None:
            raise RuntimeError("start_run must be called first")
        return self._run_dir

    def log_param(self, key: str, value: object) -> None:
        self._params[key] = value

    def log_metric(self, key: str, value: float) -> None:
        self._metrics[key] = value

    def log_dict(self, data: Any, artifact_file: str) -> None:
        path = self._require_run() / artifact_file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def log_artifact(self, path: str | Path) -> None:
        source = Path(path)
        target = self._require_run() / "artifacts" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    def end_run(self) -> None:
        run_dir = self._require_run()
        (run_dir / "params.json").write_text(
            json.dumps(self._params, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (run_dir / "metrics.json").write_text(
            json.dumps(self._metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


class MlflowTracker:
    """Тонкая обёртка над MLflow tracking API."""

    kind = "mlflow"

    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str,
        artifact_uri: str | None = None,
    ) -> None:
        import mlflow

        self._mlflow = mlflow
        self._tracking_uri = tracking_uri
        self._experiment_name = experiment_name
        self._artifact_uri = artifact_uri
        self._run = None

    def start_run(self, run_name: str) -> None:
        self._mlflow.set_tracking_uri(self._tracking_uri)
        client = self._mlflow.tracking.MlflowClient()
        if client.get_experiment_by_name(self._experiment_name) is None:
            client.create_experiment(
                self._experiment_name,
                artifact_location=self._artifact_uri,
            )
        self._mlflow.set_experiment(self._experiment_name)
        self._run = self._mlflow.start_run(run_name=run_name)

    def log_param(self, key: str, value: object) -> None:
        self._mlflow.log_param(key, value)

    def log_metric(self, key: str, value: float) -> None:
        self._mlflow.log_metric(key, value)

    def log_dict(self, data: Any, artifact_file: str) -> None:
        self._mlflow.log_dict(data, artifact_file)

    def log_artifact(self, path: str | Path) -> None:
        self._mlflow.log_artifact(str(path))

    def end_run(self) -> None:
        self._mlflow.end_run()


def create_tracker(
    artifacts_dir: str | Path,
    *,
    use_mlflow: bool = True,
    tracking_uri: str | None = None,
    tracking_dir: str | Path | None = None,
    experiment_name: str = "lab2-similarity",
) -> Tracker:
    """Возвращает MLflow tracker или локальный fallback без MLflow.

    MLflow 3 отвергает файловый store в path с компонентом ``artifacts``,
    поэтому по умолчанию используется SQLite внутри ``artifacts_dir``.
    """

    if use_mlflow:
        try:
            base = Path(artifacts_dir).resolve()
            if tracking_uri is None:
                tracking_root = (
                    Path(tracking_dir).resolve()
                    if tracking_dir is not None
                    else base
                )
                uri = f"sqlite:///{tracking_root / 'mlflow.db'}"
            else:
                uri = tracking_uri
            artifact_uri = (base / "mlartifacts").as_uri()
            return MlflowTracker(uri, experiment_name, artifact_uri)
        except ImportError:
            pass
    return LocalJsonTracker(Path(artifacts_dir) / "local_runs")


@dataclass(frozen=True)
class LoggedExperiment:
    result: ExperimentResult
    files: dict[str, Path]
    tracker_kind: str
    run_name: str


def _metric_values(result: ExperimentResult) -> dict[str, float]:
    return {
        "baseline_test_precision": result.baseline_test.precision,
        "baseline_test_recall": result.baseline_test.recall,
        "baseline_test_f1": result.baseline_test.f1,
        "model_test_precision": result.model_test.precision,
        "model_test_recall": result.model_test.recall,
        "model_test_f1": result.model_test.f1,
        "baseline_train_f1": result.baseline_train.f1,
        "model_train_f1": result.model_train.f1,
        "undefined_test_rate": result.baseline_test.undefined_rate,
    }


def _log_result(
    result: ExperimentResult,
    artifacts_dir: str | Path,
    *,
    use_mlflow: bool,
    tracking_uri: str | None,
) -> LoggedExperiment:
    files = write_experiment_artifacts(result, artifacts_dir)
    tracker = create_tracker(
        artifacts_dir, use_mlflow=use_mlflow, tracking_uri=tracking_uri
    )
    run_name = f"lab2-{result.fingerprint[:12]}"
    tracker.start_run(run_name)
    try:
        tracker.log_param("seed", result.seed)
        tracker.log_param("threshold", result.threshold)
        tracker.log_param("train_pairs", len(result.train_pair_ids))
        tracker.log_param("test_pairs", len(result.test_pair_ids))
        tracker.log_param("model_kind", result.model_kind)
        tracker.log_param("feature_names", ",".join(result.feature_names))
        for key, value in _metric_values(result).items():
            tracker.log_metric(key, value)
        tracker.log_dict(result.as_dict(), "experiment.json")
        tracker.log_dict(
            {
                "train_families": list(result.train_families),
                "test_families": list(result.test_families),
                "train_pair_ids": list(result.train_pair_ids),
                "test_pair_ids": list(result.test_pair_ids),
            },
            "split.json",
        )
        tracker.log_dict(
            [case.as_dict() for case in result.error_cases], "errors.json"
        )
        for path in files.values():
            tracker.log_artifact(path)
    finally:
        tracker.end_run()
    return LoggedExperiment(
        result=result,
        files=files,
        tracker_kind=tracker.kind,
        run_name=run_name,
    )


def run_and_log(
    pairs: Sequence[PairRecord],
    artifacts_dir: str | Path,
    *,
    seed: int = CORPUS_SEED,
    use_mlflow: bool = True,
    tracking_uri: str | None = None,
) -> LoggedExperiment:
    """Эксперимент по уже загруженной последовательности пар."""

    result = run_experiment(pairs, seed=seed)
    return _log_result(
        result,
        artifacts_dir,
        use_mlflow=use_mlflow,
        tracking_uri=tracking_uri,
    )


def run_and_log_path(
    path: str | Path,
    artifacts_dir: str | Path,
    *,
    seed: int = CORPUS_SEED,
    use_mlflow: bool = True,
    tracking_uri: str | None = None,
) -> LoggedExperiment:
    """Потоковый эксперимент из JSONL-файла."""

    result = run_experiment_from_path(path, seed=seed)
    return _log_result(
        result,
        artifacts_dir,
        use_mlflow=use_mlflow,
        tracking_uri=tracking_uri,
    )
