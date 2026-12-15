"""Лабораторная работа 3: ограниченный исполнитель, SQLite и FastAPI."""

from .adapters import (
    AnalyzerAdapter,
    ControllableTestAdapter,
    FailingModelAdapter,
    GuardedModelAdapter,
    InvalidReportAdapter,
    ModelGate,
    RelabeledAdapter,
    ServiceAnalyzerAdapter,
    build_baseline_adapter,
    build_length_adapter,
)
from .api import create_app
from .auth import Principal, StaticTokenAuth
from .catalog import AnalyzerCatalog, AnalyzerSpec, build_default_catalog
from .errors import (
    AccessDeniedError,
    AdapterCancelledError,
    AnalyzerNotFoundError,
    AuthenticationError,
    ExecutorStoppedError,
    IdempotencyConflictError,
    InvalidModelResponseError,
    JobNotFoundError,
    Lab3Error,
    ModelUnavailableError,
    QueueFullError,
    SubmissionNotFoundError,
)
from .executor import JobExecutor
from .models import (
    AnalysisConfig,
    AnalysisJob,
    JobMetrics,
    JobStatus,
    SubmissionResult,
)
from .runs import (
    LocalJsonRunRecorder,
    MlflowRunRecorder,
    NoopRunRecorder,
    RunRecorder,
)
from .runtime import Lab3Runtime, Lab3Settings, build_runtime
from .service import AnalysisJobService
from .store import InMemoryJobStore, JobStore, SQLiteJobStore

__all__ = [
    "AccessDeniedError",
    "AdapterCancelledError",
    "AnalysisConfig",
    "AnalysisJob",
    "AnalysisJobService",
    "AnalyzerAdapter",
    "AnalyzerCatalog",
    "AnalyzerNotFoundError",
    "AnalyzerSpec",
    "AuthenticationError",
    "ControllableTestAdapter",
    "ExecutorStoppedError",
    "FailingModelAdapter",
    "GuardedModelAdapter",
    "IdempotencyConflictError",
    "InMemoryJobStore",
    "InvalidModelResponseError",
    "InvalidReportAdapter",
    "JobExecutor",
    "JobMetrics",
    "JobNotFoundError",
    "JobStatus",
    "JobStore",
    "Lab3Error",
    "Lab3Runtime",
    "Lab3Settings",
    "LocalJsonRunRecorder",
    "MlflowRunRecorder",
    "ModelGate",
    "ModelUnavailableError",
    "NoopRunRecorder",
    "Principal",
    "QueueFullError",
    "RelabeledAdapter",
    "RunRecorder",
    "SQLiteJobStore",
    "ServiceAnalyzerAdapter",
    "StaticTokenAuth",
    "SubmissionNotFoundError",
    "SubmissionResult",
    "build_baseline_adapter",
    "build_default_catalog",
    "build_length_adapter",
    "build_runtime",
    "create_app",
]
