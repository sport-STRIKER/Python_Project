"""Сервисный слой ЛР3: постановка, идемпотентность, отмена."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Mapping
from typing import Any

from lab1.hashing import compute_submission_hash
from lab1.models import Submission
from lab1.parser import SubmissionParser

from .catalog import AnalyzerCatalog
from .errors import (
    IdempotencyConflictError,
    JobNotFoundError,
    QueueFullError,
    SubmissionNotFoundError,
)
from .executor import JobExecutor
from .models import AnalysisJob, JobStatus, SubmissionResult, utcnow
from .runs import NoopRunRecorder, RunRecorder
from .store import JobStore


class AnalysisJobService:
    """Постановка job отделена от выполнения.

    Все методы, меняющие состояние постановки, сериализуются одним
    ``asyncio.Lock``. SQLite-транзакции хранилища обеспечивают атомарность
    отчёта и статуса.
    """

    def __init__(
        self,
        *,
        store: JobStore,
        executor: JobExecutor,
        catalog: AnalyzerCatalog,
        run_recorder: RunRecorder | None = None,
        default_timeout_s: float = 30.0,
    ) -> None:
        if default_timeout_s <= 0:
            raise ValueError("default_timeout_s must be positive")
        self._store = store
        self._executor = executor
        self._catalog = catalog
        self._run_recorder = run_recorder or NoopRunRecorder()
        self._default_timeout_s = default_timeout_s
        self._lock = asyncio.Lock()
        self._started = False

    @property
    def store(self) -> JobStore:
        return self._store

    @property
    def executor(self) -> JobExecutor:
        return self._executor

    @property
    def catalog(self) -> AnalyzerCatalog:
        return self._catalog

    async def start(self, *, recover: bool = True) -> dict[str, int]:
        if self._started:
            return {"interrupted": 0, "recovered": 0}
        interrupted = 0
        recovered = 0
        if recover:
            interrupted = self._store.mark_interrupted_running(utcnow())
            queued = self._store.list_queued_jobs()
        else:
            queued = ()
        # recovered = jobs actually adopted by the bounded scheduler (queue +
        # in-memory backlog), not merely the number of rows in SQLite.
        recovered = await self._executor.start(queued)
        self._started = True
        return {"interrupted": interrupted, "recovered": recovered}

    def _ensure_started(self) -> None:
        if not self._started:
            raise RuntimeError("service is not started; call await start() first")

    def submit_submission(
        self, payload: Mapping[str, Any]
    ) -> tuple[Submission, str, bool]:
        parser = SubmissionParser()
        submission = parser.parse_mapping(dict(payload))
        content_hash = compute_submission_hash(submission)
        stored, created = self._store.add_submission(submission, content_hash)
        return stored, content_hash, created

    async def submit_analysis(
        self,
        submission_id: str,
        analyzer_id: str,
        *,
        idempotency_key: str | None = None,
        timeout_s: float | None = None,
    ) -> SubmissionResult:
        self._ensure_started()
        if timeout_s is not None and timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        async with self._lock:
            submission = self._store.get_submission(submission_id)
            if submission is None:
                raise SubmissionNotFoundError(
                    f"submission not found: {submission_id!r}",
                    field="submission_id",
                )
            submission_hash = compute_submission_hash(submission)
            existing = (
                self._store.find_job_by_idempotency_key(idempotency_key)
                if idempotency_key is not None
                else None
            )
            if existing is not None:
                # Ключ уже использован. Сначала проверяем analyzer_id, чтобы
                # неизвестный анализатор с тем же ключом давал 409, а не 400.
                if existing.analyzer_id != analyzer_id:
                    raise IdempotencyConflictError(
                        (
                            "idempotency_key was already used with a different "
                            "submission_hash/analyzer_id/config_hash"
                        ),
                        field="idempotency_key",
                    )
                config_hash = self._catalog.config_hash(analyzer_id)
                same_payload = (
                    existing.submission_hash == submission_hash
                    and existing.config_hash == config_hash
                )
                if same_payload:
                    return SubmissionResult(job=existing, created=False)
                raise IdempotencyConflictError(
                    (
                        "idempotency_key was already used with a different "
                        "submission_hash/analyzer_id/config_hash"
                    ),
                    field="idempotency_key",
                )
            spec = self._catalog.get(analyzer_id)
            config_hash = self._catalog.config_hash(analyzer_id)
            # Проверка до создания job: при переполнении job не появляется,
            # а исходная сдача остаётся в хранилище.
            self._executor.ensure_capacity()
            job_id = f"job-{uuid.uuid4().hex}"
            attempt_no = self._store.next_attempt_no(
                submission_id, analyzer_id
            )
            params = {
                "submission_id": submission_id,
                "submission_hash": submission_hash,
                "analyzer_id": analyzer_id,
                "config_hash": config_hash,
                "attempt_no": attempt_no,
                "model_version": spec.model_version,
                "prompt_version": spec.prompt_version,
                "batch_size": spec.batch_size,
            }
            run_ref = self._run_recorder.start_run(job_id, params)
            job = AnalysisJob(
                job_id=job_id,
                submission_id=submission_id,
                submission_hash=submission_hash,
                analyzer_id=analyzer_id,
                config_hash=config_hash,
                status=JobStatus.QUEUED,
                attempt_no=attempt_no,
                created_at=utcnow(),
                timeout_s=timeout_s or self._default_timeout_s,
                idempotency_key=idempotency_key,
                model_version=spec.model_version,
                prompt_version=spec.prompt_version,
                mlflow_run_id=run_ref,
                batch_size=spec.batch_size,
            )
            try:
                stored_job = self._store.add_job(job)
                self._executor.enqueue(stored_job)
            except QueueFullError:
                # Крайне редкая гонка между ensure_capacity и enqueue.
                self._store.mark_failed(
                    job_id,
                    "queue_full",
                    "queue became full during submission",
                    utcnow(),
                )
                raise
            except Exception:
                self._run_recorder.finish_run(
                    run_ref, status=JobStatus.FAILED.value, error="submission_failed"
                )
                raise
            return SubmissionResult(job=stored_job, created=True)

    def get_job(self, job_id: str) -> AnalysisJob:
        job = self._store.get_job(job_id)
        if job is None:
            raise JobNotFoundError(
                f"job not found: {job_id!r}", field="job_id"
            )
        return job

    def get_reports(self, submission_id: str) -> tuple[Any, ...]:
        if self._store.get_submission(submission_id) is None:
            raise SubmissionNotFoundError(
                f"submission not found: {submission_id!r}",
                field="submission_id",
            )
        return self._store.list_reports(submission_id)

    def get_job_report(self, job_id: str):
        job = self.get_job(job_id)
        return self._store.get_report(job.job_id)

    async def cancel_job(self, job_id: str) -> AnalysisJob:
        self.get_job(job_id)
        return await self._executor.cancel(job_id)

    async def wait_finished(
        self, job_id: str, timeout: float | None = None
    ) -> AnalysisJob:
        return await self._executor.wait_finished(job_id, timeout=timeout)

    async def shutdown(self, *, close_store: bool = True) -> None:
        await self._executor.stop()
        self._started = False
        if close_store:
            self._store.close()


__all__ = ["AnalysisJobService"]
