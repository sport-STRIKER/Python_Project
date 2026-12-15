"""Append-only journal over the Lab 3 SQLite transaction boundary."""

import json
import logging
from contextvars import ContextVar
from time import monotonic

from lab3.errors import Lab3Error
from lab3.executor import JobExecutor
from lab3.models import JobStatus, utcnow
from lab3.store import SQLiteJobStore

current_job = ContextVar("lab4_job")
log = logging.getLogger("lab4.events")
VERSION = "1.0.0"


class TracedExecutor(JobExecutor):
    async def _execute_job(self, job_id):
        # The factory runs in this task, before dispatch to the pool.
        token = current_job.set(job_id)
        try:
            await super()._execute_job(job_id)
        finally:
            current_job.reset(token)


class ReleaseStore(SQLiteJobStore):
    def __init__(self, path, checkpoint=lambda point: None, assignments=None):
        self.assignments = assignments
        super().__init__(path)
        self.checkpoint = checkpoint
        self._conn.executescript("""
        CREATE TABLE IF NOT EXISTS events(
          seq INTEGER PRIMARY KEY, job_id TEXT REFERENCES analysis_jobs NOT NULL,
          attempt_no INTEGER NOT NULL, status TEXT NOT NULL, duration_ms REAL NOT NULL,
          error_code TEXT, analyzer_version TEXT NOT NULL, at TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS by_job ON events(job_id,seq);
        CREATE UNIQUE INDEX IF NOT EXISTS one_ack ON events(job_id) WHERE status='ack';
        CREATE TABLE IF NOT EXISTS decisions(
          decision_id TEXT PRIMARY KEY, report_id TEXT NOT NULL REFERENCES analysis_reports,
          teacher_id TEXT NOT NULL, outcome TEXT NOT NULL CHECK(outcome IN
          ('no_issue','needs_clarification','policy_violation')),
          rationale TEXT NOT NULL, created_at TEXT NOT NULL,
          CHECK(outcome!='policy_violation' OR length(trim(rationale))>0));
        """)

    def add_submission(self, submission, content_hash):
        # Reject unknown assignments before Lab 3 constructs the worker context.
        if (
            self.assignments is not None
            and submission.assignment_id not in self.assignments.ids()
        ):
            raise Lab3Error(
                "unknown assignment", code="unknown_assignment", field="assignment_id"
            )
        return super().add_submission(submission, content_hash)

    def _mark_terminal(self, job_id, status, code, message, finished_at):
        with self._lock:
            previous = self.require_job(job_id)
            result = super()._mark_terminal(job_id, status, code, message, finished_at)
            if not previous.status.terminal:
                events = self.history(job_id)
                self.event(
                    job_id,
                    events[-1]["attempt_no"] if events else 0,
                    status.value,
                    code,
                )
            return result

    def event(self, job_id, no, status, error=None, started=None):
        elapsed = round(1000 * (monotonic() - started), 3) if started is not None else 0
        fields = dict(
            job_id=job_id,
            attempt_no=no,
            status=status,
            duration_ms=elapsed,
            error_code=error,
            analyzer_version=VERSION,
            at=utcnow().isoformat(),
        )
        with self._transaction() as db:
            db.execute(
                """INSERT INTO events(job_id,attempt_no,status,duration_ms,
                        error_code,analyzer_version,at) VALUES
                        (:job_id,:attempt_no,:status,:duration_ms,:error_code,:analyzer_version,:at)""",
                fields,
            )
        log.info(json.dumps(dict(fields, correlation_id=job_id)))

    def history(self, job_id):
        return [
            dict(row, correlation_id=job_id)
            for row in self._read(
                "SELECT * FROM events WHERE job_id=? ORDER BY seq", (job_id,)
            )
        ]

    def mark_succeeded(self, job_id, report, finished_at, mlflow_run_id=None):
        with self._lock:
            job = self.require_job(job_id)
            if job.status.terminal:
                return job
            no = self.history(job_id)[-1]["attempt_no"]
            self.checkpoint("before_save")
            job = super().mark_succeeded(job_id, report, finished_at, mlflow_run_id)
            self.checkpoint("after_save")
            self.event(job_id, no, "ack")
            return job

    def mark_interrupted_running(self, finished_at):
        # Single startup pass before workers exist. Never replay committed output.
        count = 0
        for job in self.list_jobs():
            if job.status not in (JobStatus.RUNNING, JobStatus.SUCCEEDED):
                continue
            key = job.job_id
            history = self.history(key)
            last = history[-1] if history else {}
            no = last.get("attempt_no", 0)
            if job.status == JobStatus.SUCCEEDED:
                if last.get("status") != "ack":
                    self.event(key, no, "ack", "recovered_commit")
                continue
            count += 1
            if last.get("status") not in ("review", "interrupted"):
                self.event(key, no, "interrupted", "worker_lost")
            with self._transaction() as db:
                db.execute(
                    "UPDATE analysis_jobs SET status='queued' WHERE job_id=? AND status='running'",
                    (key,),
                )
        return count

    def summary(self, assignment):
        rows = self._read(
            """SELECT j.status,count(*) n,
           coalesce(sum(max(coalesce(e.calls,0)-1,0)),0) retries,
           coalesce(sum(e.ms),0) ms FROM analysis_jobs j
           JOIN submissions s USING(submission_id)
           LEFT JOIN (SELECT job_id, sum(status='started') calls, sum(duration_ms) ms
                      FROM events GROUP BY job_id) e USING(job_id)
           WHERE s.assignment_id=? GROUP BY j.status""",
            (assignment,),
        )
        return dict(
            statuses={r["status"]: r["n"] for r in rows},
            retries=sum(r["retries"] for r in rows),
            duration_ms=round(sum(r["ms"] for r in rows), 3),
        )

    def decide(self, decision):
        with self._transaction() as db:
            db.execute(
                """INSERT INTO decisions VALUES
                (:decision_id,:report_id,:teacher_id,:outcome,:rationale,:created_at)""",
                decision.model_dump(mode="json"),
            )

    def decisions(self, report_id):
        return [
            dict(row)
            for row in self._read(
                "SELECT * FROM decisions WHERE report_id=? ORDER BY rowid", (report_id,)
            )
        ]

    def report_owner(self, report_id):
        rows = self._read(
            "SELECT job_id,submission_id FROM analysis_reports WHERE report_id=?",
            (report_id,),
        )
        return rows[0] if rows else None
