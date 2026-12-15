from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from lab1.analysis.contracts import AnalysisReport
from lab1.exceptions import SubmissionConflictError
from lab1.models import Submission, SubmissionContent

from lab3.adapters import ControllableTestAdapter
from lab3.auth import StaticTokenAuth
from lab3.catalog import AnalyzerSpec
from lab3.cli import main as cli_main
from lab3.errors import IdempotencyConflictError
from lab3.models import AnalysisJob, JobStatus, utcnow
from lab3.runs import NoopRunRecorder
from lab3.runtime import Lab3Settings, build_runtime
from lab3.store import InMemoryJobStore, SQLiteJobStore

from lab3_helpers import (
    make_assignments,
    make_runtime,
    make_submission,
)


def make_report(
    submission: Submission, *, analyzer_id: str = "test"
) -> AnalysisReport:
    return AnalysisReport(
        analyzer_id=analyzer_id,
        analyzer_version="1.0",
        submission_id=submission.submission_id,
        assignment_id=submission.assignment_id,
        score=0.75,
        rubric_feedback="report",
        metadata={"config_hash": "x"},
    )


def make_job(
    submission: Submission,
    *,
    job_id: str = "job-1",
    status: JobStatus = JobStatus.QUEUED,
    idempotency_key: str | None = "key-1",
    analyzer_id: str = "test",
) -> AnalysisJob:
    return AnalysisJob(
        job_id=job_id,
        submission_id=submission.submission_id,
        submission_hash=f"hash-{submission.submission_id}",
        analyzer_id=analyzer_id,
        config_hash="config-hash",
        status=status,
        attempt_no=1,
        created_at=datetime(2026, 3, 1, tzinfo=timezone.utc),
        timeout_s=5.0,
        idempotency_key=idempotency_key,
        model_version="test-v1",
        batch_size=2,
    )


@pytest.mark.parametrize(
    "store_factory",
    [InMemoryJobStore, lambda: SQLiteJobStore(":memory:")],
    ids=["memory", "sqlite"],
)
def test_store_contract_memory_and_sqlite(store_factory) -> None:
    store = store_factory()
    try:
        submission = make_submission(0)
        stored, created = store.add_submission(
            submission, f"hash-{submission.submission_id}"
        )
        assert created is True
        assert stored.submission_id == submission.submission_id
        duplicate, created_again = store.add_submission(
            submission, f"hash-{submission.submission_id}"
        )
        assert created_again is False
        assert duplicate.submission_id == submission.submission_id

        conflicting = make_submission(0, submission_id=submission.submission_id)
        conflicting = conflicting.model_copy(
            update={
                "content": SubmissionContent(text="different", code="different")
            }
        )
        with pytest.raises(SubmissionConflictError):
            store.add_submission(conflicting, "different-hash")
        assert (
            store.get_submission(submission.submission_id).content.text
            == submission.content.text
        )

        job = make_job(submission)
        assert store.add_job(job) == job
        assert store.get_job(job.job_id) == job
        assert store.find_job_by_idempotency_key("key-1") == job
        assert store.next_attempt_no(submission.submission_id, "test") == 2

        running = store.mark_running(job.job_id, utcnow())
        assert running.status is JobStatus.RUNNING
        report = make_report(submission)
        done = store.mark_succeeded(job.job_id, report, utcnow())
        assert done.status is JobStatus.SUCCEEDED
        assert store.get_report(job.job_id) == report
        assert store.list_reports(submission.submission_id) == (report,)
        assert store.list_jobs(submission.submission_id) == (done,)
    finally:
        store.close()


def test_sqlite_rollback_keeps_status_without_result() -> None:
    store = SQLiteJobStore(":memory:")
    try:
        submission = make_submission(0)
        store.add_submission(submission, "hash")
        job = make_job(submission, job_id="rollback")
        store.add_job(job)
        store.mark_running(job.job_id, utcnow())
        store._conn.execute(
            "CREATE TRIGGER trg_force_failure "
            "BEFORE UPDATE OF status ON analysis_jobs "
            "WHEN NEW.status = 'succeeded' "
            "BEGIN SELECT RAISE(ABORT, 'forced failure'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            store.mark_succeeded(job.job_id, make_report(submission), utcnow())

        # Отчёт и статус откатились вместе.
        assert store.get_report(job.job_id) is None
        assert store.get_job(job.job_id).status is JobStatus.RUNNING

        store._conn.execute("DROP TRIGGER trg_force_failure")
        succeeded = store.mark_succeeded(
            job.job_id, make_report(submission), utcnow()
        )
        assert succeeded.status is JobStatus.SUCCEEDED
        assert store.get_report(job.job_id) is not None
    finally:
        store.close()


def test_idempotency_repeat_and_conflict() -> None:
    async def scenario() -> None:
        adapter = ControllableTestAdapter("idem")
        runtime = await make_runtime(
            adapter=adapter, concurrency=2, queue_limit=10
        )
        await runtime.start()
        try:
            first = make_submission(0)
            second = make_submission(1)
            for item in (first, second):
                runtime.store.add_submission(item, f"hash-{item.submission_id}")

            one = await runtime.service.submit_analysis(
                first.submission_id, "idem", idempotency_key="same-key"
            )
            two = await runtime.service.submit_analysis(
                first.submission_id, "idem", idempotency_key="same-key"
            )
            assert one.created is True
            assert two.created is False
            assert one.job.job_id == two.job.job_id

            with pytest.raises(IdempotencyConflictError):
                await runtime.service.submit_analysis(
                    second.submission_id, "idem", idempotency_key="same-key"
                )
            with pytest.raises(IdempotencyConflictError):
                await runtime.service.submit_analysis(
                    first.submission_id,
                    "another-analyzer",
                    idempotency_key="same-key",
                )
        finally:
            await runtime.close()

    asyncio.run(scenario())


class FlakyAdapter:
    analyzer_id = "flaky"
    analyzer_version = "1.0"
    model_version = "flaky-v1"
    prompt_version = None
    batch_size = 1

    def __init__(self) -> None:
        self.fail = True
        self.calls = 0

    def analyze(self, submission, context):
        self.calls += 1
        if self.fail:
            raise RuntimeError("first attempt fails")
        return make_report(submission, analyzer_id="flaky")


def test_retry_after_failure_uses_new_key_and_attempt_number() -> None:
    async def scenario() -> None:
        adapter = FlakyAdapter()
        runtime = await make_runtime(
            adapter=adapter, concurrency=1, queue_limit=5
        )
        await runtime.start()
        try:
            submission = make_submission(0)
            runtime.store.add_submission(
                submission, f"hash-{submission.submission_id}"
            )
            first = await runtime.service.submit_analysis(
                submission.submission_id, "flaky", idempotency_key="attempt-1"
            )
            failed = await runtime.service.wait_finished(
                first.job.job_id, timeout=10
            )
            assert failed.status is JobStatus.FAILED
            assert failed.attempt_no == 1

            adapter.fail = False
            second = await runtime.service.submit_analysis(
                submission.submission_id, "flaky", idempotency_key="attempt-2"
            )
            succeeded = await runtime.service.wait_finished(
                second.job.job_id, timeout=10
            )
            assert succeeded.status is JobStatus.SUCCEEDED
            assert succeeded.attempt_no == 2
            history = runtime.store.list_jobs(submission.submission_id)
            assert [job.attempt_no for job in history] == [1, 2]
            assert [job.status for job in history] == [
                JobStatus.FAILED,
                JobStatus.SUCCEEDED,
            ]
        finally:
            await runtime.close()

    asyncio.run(scenario())


def _runtime_settings(tmp_path: Path) -> Lab3Settings:
    return Lab3Settings(
        db_path=tmp_path / "lab3.db",
        assignments_path=Path(__file__).resolve().parents[1]
        / "data"
        / "assignments.json",
        auth_path=Path(__file__).resolve().parents[1] / "data" / "auth.json",
        runs_dir=tmp_path / "runs",
        concurrency_limit=2,
        queue_limit=10,
        default_timeout_s=10.0,
    )


def test_restart_recovers_queued_job_and_marks_running_interrupted(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        settings = _runtime_settings(tmp_path)
        store = SQLiteJobStore(settings.db_path)
        submission = make_submission(0, assignment_id="lab1-python-core")
        store.add_submission(submission, f"hash-{submission.submission_id}")
        queued = replace(
            make_job(submission, job_id="queued-job", analyzer_id="restart"),
            submission_hash=f"hash-{submission.submission_id}",
        )
        store.add_job(queued)
        running = replace(
            make_job(submission, job_id="running-job", analyzer_id="restart"),
            submission_hash=f"hash-{submission.submission_id}",
            status=JobStatus.RUNNING,
            idempotency_key="running-key",
        )
        store.add_job(running)
        store.close()

        adapter = ControllableTestAdapter("restart")
        spec = AnalyzerSpec(
            analyzer_id="restart",
            factory=lambda: adapter,
            analyzer_version="1.0",
            model_version="test-v1",
        )
        runtime = build_runtime(
            settings,
            adapter_specs={"restart": spec},
            assignment_catalog=make_assignments(),
            auth=StaticTokenAuth.from_mapping(
                {"t": {"role": "student", "subject_id": "student-1"}}
            ),
            run_recorder=NoopRunRecorder(),
        )
        try:
            recovered = await runtime.start(recover=True)
            assert recovered["interrupted"] == 1
            assert recovered["recovered"] == 1
            job = await runtime.service.wait_finished(
                "queued-job", timeout=10
            )
            assert job.status is JobStatus.SUCCEEDED
            interrupted = runtime.store.get_job("running-job")
            assert interrupted.status is JobStatus.FAILED
            assert interrupted.error_code == "interrupted"
            assert runtime.store.get_report("queued-job") is not None
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_restart_drains_recovery_backlog_bounded(tmp_path: Path) -> None:
    async def scenario() -> None:
        settings = replace(
            _runtime_settings(tmp_path), concurrency_limit=1, queue_limit=2
        )
        store = SQLiteJobStore(settings.db_path)
        for index in range(5):
            submission = make_submission(
                index,
                submission_id=f"recovered-{index}",
                assignment_id="lab1-python-core",
            )
            store.add_submission(
                submission, f"hash-{submission.submission_id}"
            )
            job = replace(
                make_job(
                    submission,
                    job_id=f"recovered-{index}",
                    analyzer_id="restart",
                ),
                submission_hash=f"hash-{submission.submission_id}",
                idempotency_key=f"recovered-key-{index}",
            )
            store.add_job(job)
        store.close()

        adapter = ControllableTestAdapter("restart", block=True)
        spec = AnalyzerSpec(
            analyzer_id="restart",
            factory=lambda: adapter,
            analyzer_version="1.0",
            model_version="test-v1",
        )
        runtime = build_runtime(
            settings,
            adapter_specs={"restart": spec},
            assignment_catalog=make_assignments(),
            auth=StaticTokenAuth.from_mapping(
                {"t": {"role": "student", "subject_id": "student-1"}}
            ),
            run_recorder=NoopRunRecorder(),
        )
        try:
            recovered = await runtime.start(recover=True)
            assert recovered == {"interrupted": 0, "recovered": 5}
            assert await asyncio.to_thread(
                adapter.wait_for_started, 1, 5.0
            )
            assert runtime.executor.active_count <= 1
            assert (
                runtime.executor.pending_count
                <= runtime.executor.queue_limit
            )

            adapter.release()
            jobs = await asyncio.gather(
                *(
                    runtime.service.wait_finished(
                        f"recovered-{index}", timeout=10
                    )
                    for index in range(5)
                )
            )
            assert all(job.status is JobStatus.SUCCEEDED for job in jobs)
            assert runtime.store.list_queued_jobs() == ()
            assert runtime.executor.pending_count == 0
            assert runtime.executor.backlog_count == 0
            assert runtime.executor.active_count == 0
        finally:
            adapter.release()
            await runtime.close()

    asyncio.run(scenario())


def test_submission_version_is_immutable() -> None:
    store = InMemoryJobStore()
    try:
        original = make_submission(0)
        store.add_submission(original, "original-hash")
        changed = original.model_copy(
            update={
                "content": SubmissionContent(text="new text", code="new code")
            }
        )
        with pytest.raises(SubmissionConflictError):
            store.add_submission(changed, "changed-hash")
        assert store.get_submission(original.submission_id) == original
        assert (
            store.get_submission_hash(original.submission_id)
            == "original-hash"
        )
    finally:
        store.close()


def test_cli_submit_analyze_status_report_persists(tmp_path: Path, capsys) -> None:
    payload = {
        "submission_id": "cli-1",
        "assignment_id": "lab1-python-core",
        "content": {
            "text": "Line one.\n\nLine three.",
            "code": "def solve(data):\n    result = []\n    return result",
        },
        "ai_declaration": {
            "used": True,
            "tools": ["ChatGPT"],
            "details": "test",
        },
    }
    payload_path = tmp_path / "payload.json"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    db = tmp_path / "cli.db"
    common = ["--db", str(db)]

    assert (
        cli_main(
            [
                "submit",
                "--file",
                str(payload_path),
                "--student-id",
                "student-1",
                *common,
            ]
        )
        == 0
    )
    submitted = json.loads(capsys.readouterr().out)
    assert submitted["submission_id"] == "cli-1"

    assert (
        cli_main(
            ["analyze", "--submission-id", "cli-1", *common]
        )
        == 0
    )
    analyzed = json.loads(capsys.readouterr().out)
    job_id = analyzed["job"]["job_id"]
    assert analyzed["job"]["status"] == "succeeded"
    assert analyzed["report"]["analyzer_id"] == "model-stub"

    assert cli_main(["status", "--job-id", job_id, *common]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["job"]["status"] == "succeeded"

    assert cli_main(["report", "--submission-id", "cli-1", *common]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["reports"]) == 1
    assert report["reports"][0]["submission_id"] == "cli-1"
