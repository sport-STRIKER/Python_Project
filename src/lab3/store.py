"""Хранилища ЛР3: SQLite и in-memory реализация одного контракта."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from lab1.analysis.contracts import AnalysisReport
from lab1.exceptions import SubmissionConflictError
from lab1.models import Submission

from .errors import (
    IdempotencyConflictError,
    JobNotFoundError,
    SubmissionNotFoundError,
)
from .models import (
    AnalysisJob,
    JobStatus,
    TERMINAL_STATUSES,
    iso,
    parse_iso,
    utcnow,
)

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS submissions (
    submission_id TEXT PRIMARY KEY,
    assignment_id TEXT NOT NULL,
    student_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analysis_jobs (
    job_id TEXT PRIMARY KEY,
    submission_id TEXT NOT NULL REFERENCES submissions(submission_id),
    submission_hash TEXT NOT NULL,
    analyzer_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('queued','running','succeeded','failed','timed_out','cancelled')
    ),
    attempt_no INTEGER NOT NULL,
    idempotency_key TEXT,
    timeout_s REAL NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    error_code TEXT,
    error_message TEXT,
    model_version TEXT,
    prompt_version TEXT,
    mlflow_run_id TEXT,
    batch_size INTEGER NOT NULL DEFAULT 1
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_idempotency
    ON analysis_jobs(idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_jobs_submission
    ON analysis_jobs(submission_id, created_at);

CREATE TABLE IF NOT EXISTS analysis_reports (
    report_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL UNIQUE REFERENCES analysis_jobs(job_id),
    submission_id TEXT NOT NULL,
    analyzer_id TEXT NOT NULL,
    analyzer_version TEXT NOT NULL,
    report_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- Статус succeeded не может существовать без отчёта.
CREATE TRIGGER IF NOT EXISTS trg_succeeded_requires_report
BEFORE UPDATE OF status ON analysis_jobs
WHEN NEW.status = 'succeeded'
     AND NOT EXISTS (
         SELECT 1 FROM analysis_reports WHERE job_id = NEW.job_id
     )
BEGIN
    SELECT RAISE(ABORT, 'succeeded job requires a saved report');
END;
"""


class JobStore(Protocol):
    """Контракт хранилища, используемый сервисом и исполнителем."""

    def add_submission(
        self, submission: Submission, content_hash: str
    ) -> tuple[Submission, bool]: ...

    def get_submission(self, submission_id: str) -> Submission | None: ...

    def get_submission_hash(self, submission_id: str) -> str | None: ...

    def add_job(self, job: AnalysisJob) -> AnalysisJob: ...

    def get_job(self, job_id: str) -> AnalysisJob | None: ...

    def find_job_by_idempotency_key(self, key: str) -> AnalysisJob | None: ...

    def next_attempt_no(self, submission_id: str, analyzer_id: str) -> int: ...

    def mark_running(self, job_id: str, started_at) -> AnalysisJob: ...

    def mark_succeeded(
        self,
        job_id: str,
        report: AnalysisReport,
        finished_at,
        mlflow_run_id: str | None = None,
    ) -> AnalysisJob: ...

    def mark_failed(
        self, job_id: str, code: str, message: str, finished_at
    ) -> AnalysisJob: ...

    def mark_timed_out(
        self, job_id: str, message: str, finished_at
    ) -> AnalysisJob: ...

    def mark_cancelled(
        self, job_id: str, message: str, finished_at
    ) -> AnalysisJob: ...

    def get_report(self, job_id: str) -> AnalysisReport | None: ...

    def list_reports(self, submission_id: str) -> tuple[AnalysisReport, ...]: ...

    def list_jobs(self, submission_id: str | None = None) -> tuple[AnalysisJob, ...]: ...

    def list_queued_jobs(self) -> tuple[AnalysisJob, ...]: ...

    def mark_interrupted_running(self, finished_at) -> int: ...

    def close(self) -> None: ...


def _report_json(report: AnalysisReport) -> str:
    return json.dumps(
        report.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


def _report_from_json(value: str) -> AnalysisReport:
    return AnalysisReport.model_validate(json.loads(value))


def _job_from_row(row: sqlite3.Row) -> AnalysisJob:
    return AnalysisJob(
        job_id=row["job_id"],
        submission_id=row["submission_id"],
        submission_hash=row["submission_hash"],
        analyzer_id=row["analyzer_id"],
        config_hash=row["config_hash"],
        status=JobStatus(row["status"]),
        attempt_no=row["attempt_no"],
        created_at=parse_iso(row["created_at"]),  # type: ignore[arg-type]
        timeout_s=row["timeout_s"],
        idempotency_key=row["idempotency_key"],
        started_at=parse_iso(row["started_at"]),
        finished_at=parse_iso(row["finished_at"]),
        error_code=row["error_code"],
        error_message=row["error_message"],
        model_version=row["model_version"],
        prompt_version=row["prompt_version"],
        mlflow_run_id=row["mlflow_run_id"],
        batch_size=row["batch_size"],
    )


class SQLiteJobStore:
    """SQLite-хранилище с явными транзакциями и блокировкой соединения.

    Один экземпляр рассчитан на один процесс. Все операции сериализуются
    ``threading.RLock``; это делает границы транзакций явными и не требует
    делить соединение между параллельными asyncio-задачами.
    """

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._path = str(path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self._path,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 30000")
        if self._path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.executescript(SCHEMA)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _read(self, sql: str, params: tuple[object, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    def add_submission(
        self, submission: Submission, content_hash: str
    ) -> tuple[Submission, bool]:
        payload = json.dumps(
            submission.to_domain_dict(), ensure_ascii=False, sort_keys=True
        )
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT content_hash, payload_json FROM submissions "
                "WHERE submission_id = ?",
                (submission.submission_id,),
            ).fetchone()
            if row is not None:
                if row["content_hash"] == content_hash:
                    return Submission.model_validate_json(row["payload_json"]), False
                raise SubmissionConflictError(
                    (
                        f"submission_id {submission.submission_id!r} already "
                        "exists with different content"
                    ),
                    field="submission_id",
                )
            conn.execute(
                "INSERT INTO submissions "
                "(submission_id, assignment_id, student_id, content_hash, "
                " payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    submission.submission_id,
                    submission.assignment_id,
                    submission.student_id,
                    content_hash,
                    payload,
                    iso(utcnow()),
                ),
            )
            return submission, True

    def get_submission(self, submission_id: str) -> Submission | None:
        rows = self._read(
            "SELECT payload_json FROM submissions WHERE submission_id = ?",
            (submission_id,),
        )
        if not rows:
            return None
        return Submission.model_validate_json(rows[0]["payload_json"])

    def get_submission_hash(self, submission_id: str) -> str | None:
        rows = self._read(
            "SELECT content_hash FROM submissions WHERE submission_id = ?",
            (submission_id,),
        )
        return rows[0]["content_hash"] if rows else None

    def add_job(self, job: AnalysisJob) -> AnalysisJob:
        try:
            with self._transaction() as conn:
                conn.execute(
                    "INSERT INTO analysis_jobs ("
                    "job_id, submission_id, submission_hash, analyzer_id, "
                    "config_hash, status, attempt_no, idempotency_key, "
                    "timeout_s, created_at, started_at, finished_at, "
                    "error_code, error_message, model_version, prompt_version, "
                    "mlflow_run_id, batch_size) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        job.job_id,
                        job.submission_id,
                        job.submission_hash,
                        job.analyzer_id,
                        job.config_hash,
                        job.status.value,
                        job.attempt_no,
                        job.idempotency_key,
                        job.timeout_s,
                        iso(job.created_at),
                        iso(job.started_at),
                        iso(job.finished_at),
                        job.error_code,
                        job.error_message,
                        job.model_version,
                        job.prompt_version,
                        job.mlflow_run_id,
                        job.batch_size,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            if "idempotency" in str(exc).lower() or "unique" in str(exc).lower():
                raise IdempotencyConflictError(
                    "idempotency_key already exists with another payload",
                    field="idempotency_key",
                ) from exc
            raise
        return job

    def get_job(self, job_id: str) -> AnalysisJob | None:
        rows = self._read(
            "SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)
        )
        return _job_from_row(rows[0]) if rows else None

    def require_job(self, job_id: str) -> AnalysisJob:
        job = self.get_job(job_id)
        if job is None:
            raise JobNotFoundError(f"job not found: {job_id!r}", field="job_id")
        return job

    def find_job_by_idempotency_key(self, key: str) -> AnalysisJob | None:
        rows = self._read(
            "SELECT * FROM analysis_jobs WHERE idempotency_key = ?", (key,)
        )
        return _job_from_row(rows[0]) if rows else None

    def next_attempt_no(self, submission_id: str, analyzer_id: str) -> int:
        rows = self._read(
            "SELECT COALESCE(MAX(attempt_no), 0) AS value FROM analysis_jobs "
            "WHERE submission_id = ? AND analyzer_id = ?",
            (submission_id, analyzer_id),
        )
        return int(rows[0]["value"]) + 1

    def _update_job(
        self,
        conn: sqlite3.Connection,
        job_id: str,
        **fields: object,
    ) -> None:
        assignments = ", ".join(f"{name} = ?" for name in fields)
        conn.execute(
            f"UPDATE analysis_jobs SET {assignments} WHERE job_id = ?",
            (*fields.values(), job_id),
        )

    def mark_running(self, job_id: str, started_at) -> AnalysisJob:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                raise JobNotFoundError(
                    f"job not found: {job_id!r}", field="job_id"
                )
            job = _job_from_row(row)
            if job.status is not JobStatus.QUEUED:
                return job
            self._update_job(
                conn,
                job_id,
                status=JobStatus.RUNNING.value,
                started_at=iso(started_at),
            )
            row = conn.execute(
                "SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return _job_from_row(row)

    def mark_succeeded(
        self,
        job_id: str,
        report: AnalysisReport,
        finished_at,
        mlflow_run_id: str | None = None,
    ) -> AnalysisJob:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                raise JobNotFoundError(
                    f"job not found: {job_id!r}", field="job_id"
                )
            job = _job_from_row(row)
            if job.status in TERMINAL_STATUSES:
                return job
            if job.status is not JobStatus.RUNNING:
                raise ValueError(
                    f"cannot mark job {job_id!r} succeeded from {job.status.value}"
                )
            conn.execute(
                "INSERT INTO analysis_reports "
                "(report_id, job_id, submission_id, analyzer_id, "
                " analyzer_version, report_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    f"report-{job_id}",
                    job_id,
                    report.submission_id,
                    report.analyzer_id,
                    report.analyzer_version,
                    _report_json(report),
                    iso(finished_at),
                ),
            )
            self._update_job(
                conn,
                job_id,
                status=JobStatus.SUCCEEDED.value,
                finished_at=iso(finished_at),
                error_code=None,
                error_message=None,
                mlflow_run_id=mlflow_run_id or job.mlflow_run_id,
            )
            row = conn.execute(
                "SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return _job_from_row(row)

    def _mark_terminal(
        self,
        job_id: str,
        status: JobStatus,
        code: str,
        message: str,
        finished_at,
    ) -> AnalysisJob:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                raise JobNotFoundError(
                    f"job not found: {job_id!r}", field="job_id"
                )
            job = _job_from_row(row)
            if job.status in TERMINAL_STATUSES:
                return job
            self._update_job(
                conn,
                job_id,
                status=status.value,
                finished_at=iso(finished_at),
                error_code=code,
                error_message=message,
            )
            row = conn.execute(
                "SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return _job_from_row(row)

    def mark_failed(
        self, job_id: str, code: str, message: str, finished_at
    ) -> AnalysisJob:
        return self._mark_terminal(
            job_id, JobStatus.FAILED, code, message, finished_at
        )

    def mark_timed_out(
        self, job_id: str, message: str, finished_at
    ) -> AnalysisJob:
        return self._mark_terminal(
            job_id, JobStatus.TIMED_OUT, "analysis_timeout", message, finished_at
        )

    def mark_cancelled(
        self, job_id: str, message: str, finished_at
    ) -> AnalysisJob:
        return self._mark_terminal(
            job_id, JobStatus.CANCELLED, "cancelled", message, finished_at
        )

    def get_report(self, job_id: str) -> AnalysisReport | None:
        rows = self._read(
            "SELECT report_json FROM analysis_reports WHERE job_id = ?",
            (job_id,),
        )
        return _report_from_json(rows[0]["report_json"]) if rows else None

    def list_reports(self, submission_id: str) -> tuple[AnalysisReport, ...]:
        rows = self._read(
            "SELECT report_json FROM analysis_reports "
            "WHERE submission_id = ? ORDER BY created_at",
            (submission_id,),
        )
        return tuple(_report_from_json(row["report_json"]) for row in rows)

    def list_jobs(
        self, submission_id: str | None = None
    ) -> tuple[AnalysisJob, ...]:
        if submission_id is None:
            rows = self._read(
                "SELECT * FROM analysis_jobs ORDER BY created_at, job_id"
            )
        else:
            rows = self._read(
                "SELECT * FROM analysis_jobs WHERE submission_id = ? "
                "ORDER BY created_at, job_id",
                (submission_id,),
            )
        return tuple(_job_from_row(row) for row in rows)

    def list_queued_jobs(self) -> tuple[AnalysisJob, ...]:
        rows = self._read(
            "SELECT * FROM analysis_jobs WHERE status = 'queued' "
            "ORDER BY created_at, job_id"
        )
        return tuple(_job_from_row(row) for row in rows)

    def mark_interrupted_running(self, finished_at) -> int:
        with self._transaction() as conn:
            cursor = conn.execute(
                "UPDATE analysis_jobs SET status = 'failed', "
                "error_code = 'interrupted', "
                "error_message = 'service restarted before completion', "
                "finished_at = ? WHERE status = 'running'",
                (iso(finished_at),),
            )
            return int(cursor.rowcount)

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class InMemoryJobStore:
    """In-memory реализация того же контракта для контрактных тестов."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._submissions: dict[str, tuple[Submission, str]] = {}
        self._jobs: dict[str, AnalysisJob] = {}
        self._reports: dict[str, AnalysisReport] = {}
        self._idempotency: dict[str, str] = {}

    def add_submission(
        self, submission: Submission, content_hash: str
    ) -> tuple[Submission, bool]:
        with self._lock:
            existing = self._submissions.get(submission.submission_id)
            if existing is not None:
                stored, stored_hash = existing
                if stored_hash == content_hash:
                    return stored, False
                raise SubmissionConflictError(
                    (
                        f"submission_id {submission.submission_id!r} already "
                        "exists with different content"
                    ),
                    field="submission_id",
                )
            self._submissions[submission.submission_id] = (submission, content_hash)
            return submission, True

    def get_submission(self, submission_id: str) -> Submission | None:
        with self._lock:
            item = self._submissions.get(submission_id)
            return item[0] if item else None

    def get_submission_hash(self, submission_id: str) -> str | None:
        with self._lock:
            item = self._submissions.get(submission_id)
            return item[1] if item else None

    def add_job(self, job: AnalysisJob) -> AnalysisJob:
        with self._lock:
            if job.job_id in self._jobs:
                raise ValueError(f"job already exists: {job.job_id!r}")
            if job.idempotency_key is not None:
                if job.idempotency_key in self._idempotency:
                    raise IdempotencyConflictError(
                        "idempotency_key already exists with another payload",
                        field="idempotency_key",
                    )
                self._idempotency[job.idempotency_key] = job.job_id
            self._jobs[job.job_id] = job
            return job

    def get_job(self, job_id: str) -> AnalysisJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def find_job_by_idempotency_key(self, key: str) -> AnalysisJob | None:
        with self._lock:
            job_id = self._idempotency.get(key)
            return self._jobs.get(job_id) if job_id else None

    def next_attempt_no(self, submission_id: str, analyzer_id: str) -> int:
        with self._lock:
            values = [
                job.attempt_no
                for job in self._jobs.values()
                if job.submission_id == submission_id
                and job.analyzer_id == analyzer_id
            ]
            return max(values, default=0) + 1

    def _replace(self, job_id: str, **fields: object) -> AnalysisJob:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(
                    f"job not found: {job_id!r}", field="job_id"
                )
            updated = replace(job, **fields)
            self._jobs[job_id] = updated
            return updated

    def mark_running(self, job_id: str, started_at) -> AnalysisJob:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(
                    f"job not found: {job_id!r}", field="job_id"
                )
            if job.status is not JobStatus.QUEUED:
                return job
            return self._replace(
                job_id, status=JobStatus.RUNNING, started_at=started_at
            )

    def mark_succeeded(
        self,
        job_id: str,
        report: AnalysisReport,
        finished_at,
        mlflow_run_id: str | None = None,
    ) -> AnalysisJob:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(
                    f"job not found: {job_id!r}", field="job_id"
                )
            if job.status in TERMINAL_STATUSES:
                return job
            if job.status is not JobStatus.RUNNING:
                raise ValueError(
                    f"cannot mark job {job_id!r} succeeded from {job.status.value}"
                )
            # Сначала отчёт, затем статус — под одной блокировкой.
            self._reports[job_id] = report
            updated = replace(
                job,
                status=JobStatus.SUCCEEDED,
                finished_at=finished_at,
                error_code=None,
                error_message=None,
                mlflow_run_id=mlflow_run_id or job.mlflow_run_id,
            )
            self._jobs[job_id] = updated
            return updated

    def _mark_terminal(
        self,
        job_id: str,
        status: JobStatus,
        code: str,
        message: str,
        finished_at,
    ) -> AnalysisJob:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(
                    f"job not found: {job_id!r}", field="job_id"
                )
            if job.status in TERMINAL_STATUSES:
                return job
            return self._replace(
                job_id,
                status=status,
                finished_at=finished_at,
                error_code=code,
                error_message=message,
            )

    def mark_failed(
        self, job_id: str, code: str, message: str, finished_at
    ) -> AnalysisJob:
        return self._mark_terminal(
            job_id, JobStatus.FAILED, code, message, finished_at
        )

    def mark_timed_out(
        self, job_id: str, message: str, finished_at
    ) -> AnalysisJob:
        return self._mark_terminal(
            job_id, JobStatus.TIMED_OUT, "analysis_timeout", message, finished_at
        )

    def mark_cancelled(
        self, job_id: str, message: str, finished_at
    ) -> AnalysisJob:
        return self._mark_terminal(
            job_id, JobStatus.CANCELLED, "cancelled", message, finished_at
        )

    def get_report(self, job_id: str) -> AnalysisReport | None:
        with self._lock:
            return self._reports.get(job_id)

    def list_reports(self, submission_id: str) -> tuple[AnalysisReport, ...]:
        with self._lock:
            return tuple(
                report
                for report in self._reports.values()
                if report.submission_id == submission_id
            )

    def list_jobs(
        self, submission_id: str | None = None
    ) -> tuple[AnalysisJob, ...]:
        with self._lock:
            jobs = sorted(
                self._jobs.values(), key=lambda job: (job.created_at, job.job_id)
            )
            if submission_id is not None:
                jobs = [
                    job for job in jobs if job.submission_id == submission_id
                ]
            return tuple(jobs)

    def list_queued_jobs(self) -> tuple[AnalysisJob, ...]:
        with self._lock:
            return tuple(
                sorted(
                    (
                        job
                        for job in self._jobs.values()
                        if job.status is JobStatus.QUEUED
                    ),
                    key=lambda job: (job.created_at, job.job_id),
                )
            )

    def mark_interrupted_running(self, finished_at) -> int:
        with self._lock:
            count = 0
            for job_id, job in list(self._jobs.items()):
                if job.status is JobStatus.RUNNING:
                    self._jobs[job_id] = replace(
                        job,
                        status=JobStatus.FAILED,
                        error_code="interrupted",
                        error_message="service restarted before completion",
                        finished_at=finished_at,
                    )
                    count += 1
            return count

    def close(self) -> None:
        return None


__all__ = ["InMemoryJobStore", "JobStore", "SQLiteJobStore"]
