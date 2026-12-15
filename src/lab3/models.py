"""Модель задания анализа и конфигурация анализатора ЛР3."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from lab1.config import AnalysisMode, PipelineConfig


class JobStatus(str, Enum):
    """Состояния задания.

    Переходы:
    ``queued -> running -> succeeded|failed|timed_out``;
    ``queued -> cancelled``; ``running -> cancelled``.
    Терминальные состояния назад не переходят.
    """

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in {
            JobStatus.SUCCEEDED,
            JobStatus.FAILED,
            JobStatus.TIMED_OUT,
            JobStatus.CANCELLED,
        }


TERMINAL_STATUSES = frozenset(
    {
        JobStatus.SUCCEEDED,
        JobStatus.FAILED,
        JobStatus.TIMED_OUT,
        JobStatus.CANCELLED,
    }
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def parse_iso(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


@dataclass(frozen=True)
class AnalysisConfig:
    """Фиксированная конфигурация анализа.

    ``batch_size`` и лимит параллельных вызовов модели входят в
    ``config_hash``: изменение размера пакета — это новая конфигурация, а не
    незаметное изменение поведения.
    """

    mode: AnalysisMode = AnalysisMode.ML
    prompt_template_version: str | None = None
    feature_schema_version: str = "features-v1"
    baseline_version: str = "baseline-v1"
    model_version: str = "stub-v1"
    prompt_version: str | None = None
    batch_size: int = 4
    max_model_concurrency: int = 2

    def __post_init__(self) -> None:
        try:
            mode = AnalysisMode(self.mode)
        except ValueError as exc:  # pragma: no cover - защита от прямого вызова
            raise ValueError(f"unsupported analysis mode: {self.mode!r}") from exc
        object.__setattr__(self, "mode", mode)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.max_model_concurrency < 1:
            raise ValueError("max_model_concurrency must be positive")
        if not self.baseline_version.strip():
            raise ValueError("baseline_version must not be blank")
        if not self.model_version.strip():
            raise ValueError("model_version must not be blank")
        # PipelineConfig валидирует сочетание mode/prompt/feature версий.
        self.pipeline_config()

    def pipeline_config(self) -> PipelineConfig:
        return PipelineConfig(
            mode=self.mode,
            prompt_template_version=self.prompt_template_version,
            feature_schema_version=(
                self.feature_schema_version
                if self.mode is AnalysisMode.ML
                else None
            ),
            baseline_version=self.baseline_version,
        )

    def canonical(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "prompt_template_version": self.prompt_template_version,
            "feature_schema_version": self.feature_schema_version,
            "baseline_version": self.baseline_version,
            "model_version": self.model_version,
            "prompt_version": self.prompt_version,
            "batch_size": self.batch_size,
            "max_model_concurrency": self.max_model_concurrency,
            "pipeline_hash": self.pipeline_config().config_hash,
        }

    @property
    def config_hash(self) -> str:
        return hashlib.sha256(
            canonical_json(self.canonical()).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True)
class AnalysisJob:
    """Задание анализа. Постановка и выполнение разделены."""

    job_id: str
    submission_id: str
    submission_hash: str
    analyzer_id: str
    config_hash: str
    status: JobStatus
    attempt_no: int
    created_at: datetime
    timeout_s: float
    idempotency_key: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error_code: str | None = None
    error_message: str | None = None
    model_version: str | None = None
    prompt_version: str | None = None
    mlflow_run_id: str | None = None
    batch_size: int = 1

    def __post_init__(self) -> None:
        if not self.job_id.strip():
            raise ValueError("job_id must not be blank")
        if not self.submission_id.strip():
            raise ValueError("submission_id must not be blank")
        if not self.analyzer_id.strip():
            raise ValueError("analyzer_id must not be blank")
        if self.attempt_no < 1:
            raise ValueError("attempt_no must be positive")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        try:
            status = JobStatus(self.status)
        except ValueError as exc:
            raise ValueError(f"unknown job status: {self.status!r}") from exc
        object.__setattr__(self, "status", status)

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "submission_id": self.submission_id,
            "submission_hash": self.submission_hash,
            "analyzer_id": self.analyzer_id,
            "config_hash": self.config_hash,
            "status": self.status.value,
            "attempt_no": self.attempt_no,
            "idempotency_key": self.idempotency_key,
            "timeout_s": self.timeout_s,
            "created_at": iso(self.created_at),
            "started_at": iso(self.started_at),
            "finished_at": iso(self.finished_at),
            "error_code": self.error_code,
            "error_message": self.error_message,
            "model_version": self.model_version,
            "prompt_version": self.prompt_version,
            "mlflow_run_id": self.mlflow_run_id,
            "batch_size": self.batch_size,
        }


@dataclass(frozen=True)
class SubmissionResult:
    job: AnalysisJob
    created: bool


@dataclass(frozen=True)
class JobMetrics:
    submitted: int = 0
    succeeded: int = 0
    failed: int = 0
    timed_out: int = 0
    cancelled: int = 0
    rejected: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "submitted": self.submitted,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "timed_out": self.timed_out,
            "cancelled": self.cancelled,
            "rejected": self.rejected,
        }

    @property
    def errors(self) -> int:
        return self.failed + self.timed_out + self.cancelled + self.rejected
