"""Замеры wall time, throughput и ошибок для ЛР3."""

from __future__ import annotations

import asyncio
import hashlib
import json
import statistics
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lab1.assignments import Assignment, AssignmentCatalog
from lab1.models import AIDeclaration, Submission, SubmissionContent

from .adapters import ControllableTestAdapter
from .catalog import AnalyzerCatalog, AnalyzerSpec
from .executor import JobExecutor
from .models import AnalysisConfig, JobStatus
from .service import AnalysisJobService
from .store import InMemoryJobStore


def _submission(index: int) -> Submission:
    return Submission(
        submission_id=f"bench-{index:03d}",
        assignment_id="lab3-bench",
        student_id=f"student-{index % 5}",
        submitted_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        content=SubmissionContent(
            text=f"benchmark submission {index}",
            code=f"def solve(data):\n    return {index}",
        ),
        ai_declaration=AIDeclaration(used=False),
    )


def _assignments() -> AssignmentCatalog:
    return AssignmentCatalog(
        [
            Assignment(
                assignment_id="lab3-bench",
                title="Lab 3 benchmark",
                min_non_empty_lines=1,
            )
        ]
    )


@dataclass(frozen=True)
class BenchmarkRow:
    mode: str
    concurrency: int
    jobs: int
    wall_s: float
    throughput_per_s: float
    errors: int
    runs_s: tuple[float, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "concurrency": self.concurrency,
            "jobs": self.jobs,
            "wall_s": self.wall_s,
            "throughput_per_s": self.throughput_per_s,
            "errors": self.errors,
            "runs_s": list(self.runs_s),
        }


@dataclass(frozen=True)
class BenchmarkReport:
    jobs: int
    delay_s: float
    repeats: int
    load_model: str
    rows: tuple[BenchmarkRow, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "jobs": self.jobs,
            "delay_s": self.delay_s,
            "repeats": self.repeats,
            "load_model": self.load_model,
            "rows": [row.as_dict() for row in self.rows],
        }


def _delay_spec(delay_s: float) -> AnalyzerSpec:
    def factory() -> ControllableTestAdapter:
        return ControllableTestAdapter(
            "bench-delay",
            delay_s=delay_s,
            model_version="bench-v1",
        )

    return AnalyzerSpec(
        analyzer_id="bench-delay",
        factory=factory,
        analyzer_version="1.0-bench",
        model_version="bench-v1",
    )


async def _measure_delay_once(
    *,
    jobs: int,
    concurrency: int,
    delay_s: float,
) -> tuple[float, int]:
    store = InMemoryJobStore()
    catalog = AnalyzerCatalog(
        {"bench-delay": _delay_spec(delay_s)},
        base_config=AnalysisConfig(),
    )
    assignments = _assignments()

    def context_builder(submission):
        from lab1.analysis.contracts import AnalysisContext

        return AnalysisContext(
            assignment=assignments.get(submission.assignment_id),
            source_name="benchmark",
        )

    executor = JobExecutor(
        store=store,
        catalog=catalog,
        context_builder=context_builder,
        concurrency_limit=concurrency,
        queue_limit=jobs + 5,
    )
    service = AnalysisJobService(
        store=store,
        executor=executor,
        catalog=catalog,
        default_timeout_s=30.0,
    )
    submissions = [_submission(index) for index in range(jobs)]
    for submission in submissions:
        store.add_submission(
            submission, f"hash-{submission.submission_id}"
        )
    await service.start(recover=False)
    try:
        started = time.perf_counter()
        job_ids: list[str] = []
        for submission in submissions:
            result = await service.submit_analysis(
                submission.submission_id, "bench-delay"
            )
            job_ids.append(result.job.job_id)
        results = await asyncio.gather(
            *(service.wait_finished(job_id, timeout=120) for job_id in job_ids)
        )
        wall = time.perf_counter() - started
        errors = sum(
            1 for job in results if job.status is not JobStatus.SUCCEEDED
        )
        return wall, errors
    finally:
        await service.shutdown()


def _delay_row(
    *, jobs: int, concurrency: int, delay_s: float, repeats: int
) -> BenchmarkRow:
    runs = [
        asyncio.run(
            _measure_delay_once(
                jobs=jobs, concurrency=concurrency, delay_s=delay_s
            )
        )
        for _ in range(repeats)
    ]
    walls = [item[0] for item in runs]
    # Total failures across repeats: never average a rare failure down to 0.
    errors = sum(item[1] for item in runs)
    median = statistics.median(walls)
    return BenchmarkRow(
        mode="delay-io",
        concurrency=concurrency,
        jobs=jobs,
        wall_s=median,
        throughput_per_s=jobs / median if median else 0.0,
        errors=errors,
        runs_s=tuple(walls),
    )


def _cpu_work(iterations: int) -> str:
    payload = b"lab3-cpu-benchmark"
    digest = hashlib.sha256(payload).digest()
    for _ in range(iterations):
        digest = hashlib.sha256(digest).digest()
    return digest.hex()


def _run_cpu_job(
    index: int,
    iterations: int,
    fail_indices: frozenset[int],
) -> str:
    """Execute the unchanged CPU workload; optional failure is injected after it.

    Failure injection exists only for measuring error accounting. It does not
    change ``_cpu_work`` or the workload size.
    """

    result = _cpu_work(iterations)
    if index in fail_indices:
        raise RuntimeError(f"injected CPU failure for job {index}")
    return result


def _cpu_sequential(
    jobs: int,
    iterations: int,
    fail_indices: frozenset[int],
) -> tuple[float, int]:
    errors = 0
    started = time.perf_counter()
    for index in range(jobs):
        try:
            _run_cpu_job(index, iterations, fail_indices)
        except Exception:
            errors += 1
    return time.perf_counter() - started, errors


def _cpu_threads(
    jobs: int,
    iterations: int,
    workers: int,
    fail_indices: frozenset[int],
) -> tuple[float, int]:
    started = time.perf_counter()
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_run_cpu_job, index, iterations, fail_indices)
            for index in range(jobs)
        ]
        for future in futures:
            try:
                future.result()
            except Exception:
                errors += 1
    return time.perf_counter() - started, errors


def _cpu_processes(
    jobs: int,
    iterations: int,
    workers: int,
    fail_indices: frozenset[int],
) -> tuple[float, int]:
    started = time.perf_counter()
    errors = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_run_cpu_job, index, iterations, fail_indices)
            for index in range(jobs)
        ]
        for future in futures:
            try:
                future.result()
            except Exception:
                errors += 1
    return time.perf_counter() - started, errors


def _cpu_row(
    *,
    mode: str,
    jobs: int,
    iterations: int,
    concurrency: int,
    repeats: int,
    fail_indices: frozenset[int] = frozenset(),
) -> BenchmarkRow:
    walls: list[float] = []
    error_runs: list[int] = []
    for _ in range(repeats):
        if mode == "cpu-sequential":
            wall, errors = _cpu_sequential(jobs, iterations, fail_indices)
        elif mode == "cpu-threads":
            wall, errors = _cpu_threads(
                jobs, iterations, concurrency, fail_indices
            )
        else:
            wall, errors = _cpu_processes(
                jobs, iterations, concurrency, fail_indices
            )
        walls.append(wall)
        error_runs.append(errors)
    median = statistics.median(walls)
    return BenchmarkRow(
        mode=mode,
        concurrency=concurrency,
        jobs=jobs,
        wall_s=median,
        throughput_per_s=jobs / median if median else 0.0,
        errors=sum(error_runs),
        runs_s=tuple(walls),
    )


def run_benchmark(
    *,
    jobs: int = 20,
    delay_s: float = 0.05,
    repeats: int = 3,
    cpu_iterations: int = 40_000,
    cpu_fail_indices: Iterable[int] = (),
) -> BenchmarkReport:
    """Сравнивает последовательный и конкурентный режимы на одном наборе.

    Модель нагрузки:
    - I/O-подобная: каждый job ждёт ``delay_s`` секунд;
    - CPU: каждый job выполняет ``cpu_iterations`` SHA-256 операций.
    """

    if jobs < 1 or repeats < 1:
        raise ValueError("jobs and repeats must be positive")
    fail_indices = frozenset(cpu_fail_indices)
    rows = [
        _delay_row(
            jobs=jobs, concurrency=1, delay_s=delay_s, repeats=repeats
        ),
        _delay_row(
            jobs=jobs, concurrency=3, delay_s=delay_s, repeats=repeats
        ),
    ]
    cpu_rows = [
        _cpu_row(
            mode="cpu-sequential",
            jobs=jobs,
            iterations=cpu_iterations,
            concurrency=1,
            repeats=repeats,
            fail_indices=fail_indices,
        ),
        _cpu_row(
            mode="cpu-threads",
            jobs=jobs,
            iterations=cpu_iterations,
            concurrency=3,
            repeats=repeats,
            fail_indices=fail_indices,
        ),
        _cpu_row(
            mode="cpu-processes",
            jobs=jobs,
            iterations=cpu_iterations,
            concurrency=3,
            repeats=repeats,
            fail_indices=fail_indices,
        ),
    ]
    return BenchmarkReport(
        jobs=jobs,
        delay_s=delay_s,
        repeats=repeats,
        load_model=(
            f"{jobs} jobs; delay={delay_s}s per job; "
            f"cpu_iterations={cpu_iterations} SHA-256 rounds"
            + (
                f"; cpu_fail_indices={sorted(fail_indices)}"
                if fail_indices
                else ""
            )
        ),
        rows=tuple(rows + cpu_rows),
    )


def write_benchmark(report: BenchmarkReport, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report.as_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output


__all__ = [
    "BenchmarkReport",
    "BenchmarkRow",
    "run_benchmark",
    "write_benchmark",
]
