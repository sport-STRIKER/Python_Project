from __future__ import annotations

import asyncio

import pytest

from lab3.adapters import (
    ControllableTestAdapter,
    FailingModelAdapter,
    GuardedModelAdapter,
    InvalidReportAdapter,
)
from lab3.errors import (
    InvalidModelResponseError,
    ModelUnavailableError,
    QueueFullError,
)
from lab3.models import JobStatus

from lab3_helpers import make_runtime, make_submission, submit_all


def test_twenty_jobs_with_limit_three() -> None:
    async def scenario() -> None:
        adapter = ControllableTestAdapter("test-slow", block=True)
        runtime = await make_runtime(
            adapter=adapter, concurrency=3, queue_limit=30
        )
        await runtime.start()
        try:
            submissions = [make_submission(index) for index in range(20)]
            job_ids = await submit_all(runtime, submissions, "test-slow")

            assert await asyncio.to_thread(
                adapter.wait_for_started, 3, 5.0
            )
            assert adapter.max_active_calls == 3
            assert runtime.executor.active_count == 3
            assert runtime.executor.pending_count == 17

            adapter.release()
            jobs = await asyncio.gather(
                *(
                    runtime.service.wait_finished(job_id, timeout=10)
                    for job_id in job_ids
                )
            )

            assert len(jobs) == 20
            assert all(job.status is JobStatus.SUCCEEDED for job in jobs)
            assert len(runtime.store.list_jobs()) == 20
            assert sum(
                len(runtime.store.list_reports(item.submission_id))
                for item in submissions
            ) == 20
            assert adapter.max_active_calls == 3
        finally:
            adapter.release()
            await runtime.close()

    asyncio.run(scenario())


def test_queue_overflow_is_explicit_and_submission_survives() -> None:
    async def scenario() -> None:
        adapter = ControllableTestAdapter("test-slow", block=True)
        runtime = await make_runtime(
            adapter=adapter, concurrency=1, queue_limit=2
        )
        await runtime.start()
        try:
            submissions = [make_submission(index) for index in range(4)]
            for item in submissions:
                runtime.store.add_submission(
                    item, f"hash-{item.submission_id}"
                )

            first = await runtime.service.submit_analysis(
                submissions[0].submission_id, "test-slow"
            )
            assert await asyncio.to_thread(
                adapter.wait_for_started, 1, 5.0
            )
            second = await runtime.service.submit_analysis(
                submissions[1].submission_id, "test-slow"
            )
            third = await runtime.service.submit_analysis(
                submissions[2].submission_id, "test-slow"
            )
            assert runtime.executor.pending_count == 2

            with pytest.raises(QueueFullError) as error:
                await runtime.service.submit_analysis(
                    submissions[3].submission_id, "test-slow"
                )
            assert error.value.code == "queue_full"
            # Исходная сдача не удалена и job для неё не создан.
            assert (
                runtime.store.get_submission(submissions[3].submission_id)
                is not None
            )
            assert len(runtime.store.list_jobs()) == 3

            adapter.release()
            jobs = await asyncio.gather(
                *(
                    runtime.service.wait_finished(item.job.job_id, timeout=10)
                    for item in (first, second, third)
                )
            )
            assert all(job.status is JobStatus.SUCCEEDED for job in jobs)
        finally:
            adapter.release()
            await runtime.close()

    asyncio.run(scenario())


def test_cancel_before_start_does_not_run_adapter() -> None:
    async def scenario() -> None:
        adapter = ControllableTestAdapter("test-slow", block=True)
        runtime = await make_runtime(
            adapter=adapter, concurrency=1, queue_limit=5
        )
        await runtime.start()
        try:
            first_sub = make_submission(0)
            second_sub = make_submission(1)
            for item in (first_sub, second_sub):
                runtime.store.add_submission(
                    item, f"hash-{item.submission_id}"
                )
            first = await runtime.service.submit_analysis(
                first_sub.submission_id, "test-slow"
            )
            second = await runtime.service.submit_analysis(
                second_sub.submission_id, "test-slow"
            )
            assert await asyncio.to_thread(
                adapter.wait_for_started, 1, 5.0
            )

            cancelled = await runtime.service.cancel_job(
                second.job.job_id
            )
            assert cancelled.status is JobStatus.CANCELLED
            adapter.release()
            first_done = await runtime.service.wait_finished(
                first.job.job_id, timeout=10
            )
            second_done = await runtime.service.wait_finished(
                second.job.job_id, timeout=10
            )

            assert first_done.status is JobStatus.SUCCEEDED
            assert second_done.status is JobStatus.CANCELLED
            assert adapter.calls == (first_sub.submission_id,)
        finally:
            adapter.release()
            await runtime.close()

    asyncio.run(scenario())


def test_cancel_running_job_and_no_managed_tasks_left() -> None:
    async def scenario() -> None:
        adapter = ControllableTestAdapter("test-slow", block=True)
        runtime = await make_runtime(
            adapter=adapter, concurrency=2, queue_limit=5
        )
        await runtime.start()
        try:
            submission = make_submission(0)
            runtime.store.add_submission(
                submission, f"hash-{submission.submission_id}"
            )
            accepted = await runtime.service.submit_analysis(
                submission.submission_id, "test-slow"
            )
            assert await asyncio.to_thread(
                adapter.wait_for_started, 1, 5.0
            )

            cancelled = await runtime.service.cancel_job(
                accepted.job.job_id
            )
            assert cancelled.status is JobStatus.CANCELLED
            assert cancelled.error_code == "cancelled"
            assert runtime.executor.active_count == 0
            assert await asyncio.to_thread(
                adapter.finished_event.wait, 5.0
            )
        finally:
            adapter.release()
            await runtime.close()

    asyncio.run(scenario())


def test_timeout_has_dedicated_status_and_code() -> None:
    async def scenario() -> None:
        adapter = ControllableTestAdapter("test-slow", block=True)
        runtime = await make_runtime(
            adapter=adapter, concurrency=1, queue_limit=3, timeout_s=0.2
        )
        await runtime.start()
        try:
            submission = make_submission(0)
            runtime.store.add_submission(
                submission, f"hash-{submission.submission_id}"
            )
            accepted = await runtime.service.submit_analysis(
                submission.submission_id, "test-slow"
            )
            assert await asyncio.to_thread(
                adapter.wait_for_started, 1, 5.0
            )
            job = await runtime.service.wait_finished(
                accepted.job.job_id, timeout=10
            )

            assert job.status is JobStatus.TIMED_OUT
            assert job.error_code == "analysis_timeout"
            assert runtime.executor.active_count == 0
            assert await asyncio.to_thread(
                adapter.finished_event.wait, 5.0
            )
        finally:
            adapter.release()
            await runtime.close()

    asyncio.run(scenario())


def test_adapter_errors_have_distinct_codes_and_do_not_lose_results() -> None:
    async def scenario() -> None:
        ok = ControllableTestAdapter("ok")
        adapters = {
            "ok": ok,
            "adapter-error": FailingModelAdapter(
                "adapter-error", error=RuntimeError("boom")
            ),
            "model-down": FailingModelAdapter(
                "model-down", error=ModelUnavailableError("provider down")
            ),
            "invalid-report": InvalidReportAdapter("invalid-report"),
            "invalid-response": FailingModelAdapter(
                "invalid-response",
                error=InvalidModelResponseError("bad JSON"),
            ),
        }
        runtime = await make_runtime(
            adapters=adapters, concurrency=3, queue_limit=20
        )
        await runtime.start()
        try:
            submissions = [make_submission(index) for index in range(6)]
            for item in submissions:
                runtime.store.add_submission(
                    item, f"hash-{item.submission_id}"
                )
            jobs = []
            for index, item in enumerate(submissions):
                analyzer_id = (
                    "ok" if index < 2 else list(adapters)[index - 1]
                )
                result = await runtime.service.submit_analysis(
                    item.submission_id, analyzer_id
                )
                jobs.append(result.job.job_id)

            done = await asyncio.gather(
                *(
                    runtime.service.wait_finished(job_id, timeout=10)
                    for job_id in jobs
                )
            )
            by_analyzer = {job.analyzer_id: job for job in done}
            assert by_analyzer["ok"].status is JobStatus.SUCCEEDED
            assert by_analyzer["adapter-error"].status is JobStatus.FAILED
            assert by_analyzer["adapter-error"].error_code == "adapter_error"
            assert by_analyzer["model-down"].status is JobStatus.FAILED
            assert by_analyzer["model-down"].error_code == "model_unavailable"
            assert by_analyzer["invalid-report"].status is JobStatus.FAILED
            assert (
                by_analyzer["invalid-report"].error_code
                == "invalid_model_response"
            )
            assert (
                by_analyzer["invalid-response"].error_code
                == "invalid_model_response"
            )
            # Два успешных job не потеряны из-за остальных провалов.
            succeeded = [
                job for job in done if job.status is JobStatus.SUCCEEDED
            ]
            assert len(succeeded) == 2
            assert len(runtime.store.list_reports(submissions[0].submission_id)) == 1
            assert len(runtime.store.list_reports(submissions[1].submission_id)) == 1
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_model_concurrency_is_limited_independently_of_executor() -> None:
    async def scenario() -> None:
        inner = ControllableTestAdapter("guarded-model", block=True)
        guarded = GuardedModelAdapter(inner, max_concurrent_calls=1)
        runtime = await make_runtime(
            adapter=guarded, concurrency=3, queue_limit=10
        )
        await runtime.start()
        try:
            submissions = [make_submission(index) for index in range(3)]
            job_ids = await submit_all(
                runtime, submissions, "guarded-model"
            )
            assert await asyncio.to_thread(
                inner.wait_for_started, 1, 5.0
            )
            assert guarded.max_active_calls == 1
            inner.release()
            jobs = await asyncio.gather(
                *(
                    runtime.service.wait_finished(job_id, timeout=10)
                    for job_id in job_ids
                )
            )
            assert all(job.status is JobStatus.SUCCEEDED for job in jobs)
            assert guarded.max_active_calls == 1
        finally:
            inner.release()
            await runtime.close()

    asyncio.run(scenario())


def test_executor_stop_leaves_no_running_tasks() -> None:
    async def scenario() -> None:
        adapter = ControllableTestAdapter("test-slow", block=True)
        runtime = await make_runtime(
            adapter=adapter, concurrency=1, queue_limit=5
        )
        await runtime.start()
        submissions = [make_submission(index) for index in range(3)]
        for item in submissions:
            runtime.store.add_submission(item, f"hash-{item.submission_id}")
        for item in submissions:
            await runtime.service.submit_analysis(
                item.submission_id, "test-slow"
            )
        assert await asyncio.to_thread(adapter.wait_for_started, 1, 5.0)

        await runtime.executor.stop()

        assert runtime.executor.active_count == 0
        assert runtime.executor.pending_count == 0
        assert all(
            job.status is JobStatus.CANCELLED
            for job in runtime.store.list_jobs()
        )
        assert await asyncio.to_thread(adapter.finished_event.wait, 5.0)

    asyncio.run(scenario())


def test_cancelled_error_is_not_swallowed() -> None:
    async def scenario() -> None:
        adapter = ControllableTestAdapter(
            "cancel-error", block=True, error=asyncio.CancelledError()
        )
        runtime = await make_runtime(
            adapter=adapter, concurrency=1, queue_limit=2
        )
        await runtime.start()
        try:
            submission = make_submission(0)
            runtime.store.add_submission(
                submission, f"hash-{submission.submission_id}"
            )
            accepted = await runtime.service.submit_analysis(
                submission.submission_id, "cancel-error"
            )
            assert await asyncio.to_thread(adapter.started_event.wait, 5.0)
            task = runtime.executor._running[accepted.job.job_id]
            adapter.release()
            with pytest.raises(asyncio.CancelledError):
                await task
            job = await runtime.service.wait_finished(
                accepted.job.job_id, timeout=10
            )
            assert job.status is JobStatus.CANCELLED
            assert job.error_code == "cancelled"
        finally:
            adapter.release()
            await runtime.close()

    asyncio.run(scenario())
