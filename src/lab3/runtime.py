"""Сборка зависимостей ЛР3 для CLI и FastAPI."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from lab1.analysis.contracts import AnalysisContext
from lab1.assignments import AssignmentCatalog

from .auth import StaticTokenAuth
from .catalog import AnalyzerCatalog, AnalyzerSpec, build_default_catalog
from .executor import JobExecutor
from .models import AnalysisConfig
from .runs import LocalJsonRunRecorder, RunRecorder
from .service import AnalysisJobService
from .store import JobStore, SQLiteJobStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Lab3Settings:
    db_path: str | Path = PROJECT_ROOT / "artifacts" / "lab3" / "lab3.sqlite3"
    assignments_path: str | Path = PROJECT_ROOT / "data" / "assignments.json"
    auth_path: str | Path = PROJECT_ROOT / "data" / "auth.json"
    runs_dir: str | Path | None = PROJECT_ROOT / "artifacts" / "lab3" / "runs"
    concurrency_limit: int = 3
    queue_limit: int = 10
    default_timeout_s: float = 30.0
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    use_mlflow: bool = False
    mlflow_tracking_uri: str | None = None

    @classmethod
    def from_env(cls) -> "Lab3Settings":
        defaults = cls()
        return cls(
            db_path=os.environ.get("LAB3_DB_PATH", str(defaults.db_path)),
            assignments_path=os.environ.get(
                "LAB3_ASSIGNMENTS_PATH", str(defaults.assignments_path)
            ),
            auth_path=os.environ.get("LAB3_AUTH_PATH", str(defaults.auth_path)),
            runs_dir=os.environ.get(
                "LAB3_RUNS_DIR", str(defaults.runs_dir)
            ),
            concurrency_limit=int(
                os.environ.get("LAB3_CONCURRENCY", defaults.concurrency_limit)
            ),
            queue_limit=int(
                os.environ.get("LAB3_QUEUE_LIMIT", defaults.queue_limit)
            ),
            default_timeout_s=float(
                os.environ.get("LAB3_TIMEOUT", defaults.default_timeout_s)
            ),
            use_mlflow=os.environ.get("LAB3_USE_MLFLOW", "0") == "1",
            mlflow_tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"),
        )


@dataclass
class Lab3Runtime:
    settings: Lab3Settings
    store: JobStore
    catalog: AnalyzerCatalog
    executor: JobExecutor
    service: AnalysisJobService
    auth: StaticTokenAuth

    async def start(self, *, recover: bool = True) -> dict[str, int]:
        return await self.service.start(recover=recover)

    async def close(self) -> None:
        await self.service.shutdown()


def _build_run_recorder(settings: Lab3Settings) -> RunRecorder:
    if settings.use_mlflow:
        from .runs import MlflowRunRecorder

        uri = settings.mlflow_tracking_uri or (
            f"sqlite:///{Path(settings.db_path).with_name('mlflow.db').resolve()}"
        )
        return MlflowRunRecorder(uri)
    if settings.runs_dir is None:
        return LocalJsonRunRecorder(Path(settings.db_path).with_name("runs"))
    return LocalJsonRunRecorder(settings.runs_dir)


def build_runtime(
    settings: Lab3Settings | None = None,
    *,
    store: JobStore | None = None,
    adapter_specs: Mapping[str, AnalyzerSpec] | None = None,
    auth: StaticTokenAuth | None = None,
    run_recorder: RunRecorder | None = None,
    assignment_catalog: AssignmentCatalog | None = None,
    executor_factory: type[JobExecutor] = JobExecutor,
) -> Lab3Runtime:
    settings = settings or Lab3Settings()
    store = store or SQLiteJobStore(settings.db_path)
    catalog = (
        AnalyzerCatalog(adapter_specs, base_config=settings.analysis)
        if adapter_specs is not None
        else build_default_catalog(settings.analysis)
    )
    assignments = assignment_catalog or AssignmentCatalog.from_file(
        settings.assignments_path
    )

    def context_builder(submission) -> AnalysisContext:
        return AnalysisContext(
            assignment=assignments.get(submission.assignment_id),
            source_name="lab3",
        )

    recorder = run_recorder or _build_run_recorder(settings)
    executor = executor_factory(
        store=store,
        catalog=catalog,
        context_builder=context_builder,
        concurrency_limit=settings.concurrency_limit,
        queue_limit=settings.queue_limit,
        run_recorder=recorder,
    )
    service = AnalysisJobService(
        store=store,
        executor=executor,
        catalog=catalog,
        run_recorder=recorder,
        default_timeout_s=settings.default_timeout_s,
    )
    if auth is None:
        auth = StaticTokenAuth.from_file(settings.auth_path)
    return Lab3Runtime(
        settings=settings,
        store=store,
        catalog=catalog,
        executor=executor,
        service=service,
        auth=auth,
    )


__all__ = [
    "Lab3Runtime",
    "Lab3Settings",
    "PROJECT_ROOT",
    "build_runtime",
]
