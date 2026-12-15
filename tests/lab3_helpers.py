"""Общие построители для тестов ЛР3 (не собираются pytest как тесты)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

from lab1.analysis.contracts import AnalysisContext
from lab1.assignments import Assignment, AssignmentCatalog
from lab1.models import AIDeclaration, Submission, SubmissionContent

from lab3.adapters import AnalyzerAdapter
from lab3.catalog import AnalyzerCatalog, AnalyzerSpec
from lab3.executor import JobExecutor
from lab3.models import AnalysisConfig
from lab3.runs import NoopRunRecorder
from lab3.service import AnalysisJobService
from lab3.store import InMemoryJobStore, JobStore


def make_submission(
    index: int,
    *,
    submission_id: str | None = None,
    student_id: str = "student-1",
    assignment_id: str = "lab3-test",
) -> Submission:
    return Submission(
        submission_id=submission_id or f"sub-{index:03d}",
        assignment_id=assignment_id,
        student_id=student_id,
        submitted_at=datetime(2026, 3, 1, tzinfo=timezone.utc),
        content=SubmissionContent(
            text=f"Student text {index}.",
            code=f"def solve(data):\n    return {index}",
        ),
        ai_declaration=AIDeclaration(
            used=True, tools=["test-tool"], details="test"
        ),
    )


def make_assignments() -> AssignmentCatalog:
    return AssignmentCatalog(
        [
            Assignment(
                assignment_id="lab3-test",
                title="Lab 3 test",
                min_non_empty_lines=1,
            ),
            Assignment(
                assignment_id="lab1-python-core",
                title="Lab 1 core",
                min_non_empty_lines=1,
            ),
            Assignment(
                assignment_id="lab2-similarity",
                title="Lab 2 similarity",
                min_non_empty_lines=1,
            ),
        ]
    )


@dataclass
class Lab3TestRuntime:
    store: JobStore
    catalog: AnalyzerCatalog
    executor: JobExecutor
    service: AnalysisJobService
    assignments: AssignmentCatalog

    async def start(self) -> None:
        await self.service.start(recover=False)

    async def close(self) -> None:
        await self.service.shutdown(close_store=False)


async def make_runtime(
    *,
    adapter: AnalyzerAdapter | None = None,
    adapters: Mapping[str, AnalyzerAdapter] | None = None,
    concurrency: int = 3,
    queue_limit: int = 10,
    timeout_s: float = 5.0,
    store: JobStore | None = None,
    config: AnalysisConfig | None = None,
) -> Lab3TestRuntime:
    store = store or InMemoryJobStore()
    assignments = make_assignments()
    specs: dict[str, AnalyzerSpec] = {}
    if adapter is not None:
        specs[adapter.analyzer_id] = AnalyzerSpec(
            analyzer_id=adapter.analyzer_id,
            factory=lambda: adapter,
            analyzer_version=adapter.analyzer_version,
            model_version=adapter.model_version,
            prompt_version=adapter.prompt_version,
            batch_size=adapter.batch_size,
        )
    for analyzer_id, item in (adapters or {}).items():
        specs[analyzer_id] = AnalyzerSpec(
            analyzer_id=analyzer_id,
            factory=lambda item=item: item,
            analyzer_version=item.analyzer_version,
            model_version=item.model_version,
            prompt_version=item.prompt_version,
            batch_size=item.batch_size,
        )
    catalog = AnalyzerCatalog(
        specs, base_config=config or AnalysisConfig()
    )

    def context_builder(submission: Submission) -> AnalysisContext:
        return AnalysisContext(
            assignment=assignments.get(submission.assignment_id),
            source_name="test",
        )

    executor = JobExecutor(
        store=store,
        catalog=catalog,
        context_builder=context_builder,
        concurrency_limit=concurrency,
        queue_limit=queue_limit,
        run_recorder=NoopRunRecorder(),
    )
    service = AnalysisJobService(
        store=store,
        executor=executor,
        catalog=catalog,
        run_recorder=NoopRunRecorder(),
        default_timeout_s=timeout_s,
    )
    return Lab3TestRuntime(
        store=store,
        catalog=catalog,
        executor=executor,
        service=service,
        assignments=assignments,
    )


async def submit_all(
    runtime: Lab3TestRuntime,
    submissions: list[Submission],
    analyzer_id: str,
) -> list[str]:
    for submission in submissions:
        content_hash = f"hash-{submission.submission_id}"
        runtime.store.add_submission(submission, content_hash)
    job_ids: list[str] = []
    for submission in submissions:
        result = await runtime.service.submit_analysis(
            submission.submission_id, analyzer_id
        )
        job_ids.append(result.job.job_id)
    return job_ids


__all__ = [
    "Lab3TestRuntime",
    "make_assignments",
    "make_runtime",
    "make_submission",
    "submit_all",
]
