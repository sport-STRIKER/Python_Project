"""Ограниченный исполнитель заданий поверх asyncio + ThreadPoolExecutor."""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from lab1.analysis.contracts import AnalysisContext
from lab1.models import Submission

from .adapters import (
    AnalyzerAdapter,
    bind_cancel_event,
    request_cancel,
    validate_model_report,
)
from .catalog import AnalyzerCatalog
from .errors import (
    AdapterCancelledError,
    AnalyzerNotFoundError,
    ExecutorStoppedError,
    InvalidModelResponseError,
    JobNotFoundError,
    ModelUnavailableError,
    QueueFullError,
)
from .models import AnalysisJob, JobStatus, utcnow
from .runs import NoopRunRecorder, RunRecorder
from .store import JobStore


class JobExecutor:
    """Ограниченный исполнитель.

    - ``concurrency_limit`` worker-корутин, значит одновременно выполняется
      не более ``concurrency_limit`` заданий;
    - ``queue_limit`` — максимальная длина очереди ожидания;
    - тайм-аут и отмена переводят job в отдельные терминальные статусы;
    - синхронный адаптер вызывается в потоке, event loop не блокируется.
    """

    def __init__(
        self,
        *,
        store: JobStore,
        catalog: AnalyzerCatalog,
        context_builder: Callable[[Submission], AnalysisContext],
        concurrency_limit: int = 3,
        queue_limit: int = 10,
        run_recorder: RunRecorder | None = None,
    ) -> None:
        if concurrency_limit < 1:
            raise ValueError("concurrency_limit must be positive")
        if queue_limit < 1:
            raise ValueError("queue_limit must be positive")
        self._store = store
        self._catalog = catalog
        self._context_builder = context_builder
        self._concurrency_limit = concurrency_limit
        self._queue_limit = queue_limit
        self._run_recorder = run_recorder or NoopRunRecorder()
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=queue_limit)
        self._backlog: deque[str] = deque()
        self._owned_ids: set[str] = set()
        self._workers: list[asyncio.Task[None]] = []
        self._running: dict[str, asyncio.Task[None]] = {}
        self._active_job_ids: set[str] = set()
        self._done_events: dict[str, asyncio.Event] = {}
        self._submit_lock = asyncio.Lock()
        self._started = False
        self._stopping = False
        self._pool: ThreadPoolExecutor | None = None

    @property
    def concurrency_limit(self) -> int:
        return self._concurrency_limit

    @property
    def queue_limit(self) -> int:
        return self._queue_limit

    @property
    def active_count(self) -> int:
        return sum(1 for task in self._running.values() if not task.done())

    @property
    def pending_count(self) -> int:
        return self._queue.qsize()

    @property
    def backlog_count(self) -> int:
        """Number of persisted queued jobs waiting for a bounded queue slot."""

        return len(self._backlog)

    @property
    def started(self) -> bool:
        return self._started

    @property
    def stopping(self) -> bool:
        return self._stopping

    async def start(
        self, recovered_jobs: Sequence[AnalysisJob] | None = None
    ) -> int:
        """Start workers and adopt the whole persisted queued backlog.

        At most ``queue_limit`` job ids are put into ``asyncio.Queue`` at a
        time. The remaining recovered ids are kept in a bounded scheduler
        backlog (just ids, no asyncio tasks) and are admitted into the queue
        one-for-one as workers consume slots. Returns the number of jobs
        actually adopted by the scheduler.
        """

        if self._started:
            return 0
        self._started = True
        self._stopping = False
        self._pool = ThreadPoolExecutor(
            max_workers=self._concurrency_limit,
            thread_name_prefix="lab3-analyzer",
        )
        self._workers = [
            asyncio.create_task(self._worker(index), name=f"lab3-worker-{index}")
            for index in range(self._concurrency_limit)
        ]
        accepted = 0
        for job in recovered_jobs or ():
            if job.status is not JobStatus.QUEUED:
                continue
            if job.job_id in self._owned_ids:
                continue
            self._owned_ids.add(job.job_id)
            self._backlog.append(job.job_id)
            accepted += 1
        self._refill_from_backlog()
        return accepted

    def _refill_from_backlog(self) -> None:
        """Move backlog job ids into the bounded queue without exceeding it."""

        if self._stopping:
            return
        while self._backlog and not self._queue.full():
            job_id = self._backlog.popleft()
            try:
                self._queue.put_nowait(job_id)
            except asyncio.QueueFull:
                self._backlog.appendleft(job_id)
                break

    def ensure_capacity(self) -> None:
        if self._stopping:
            raise ExecutorStoppedError("executor is stopping")
        if not self._started:
            raise ExecutorStoppedError("executor is not started")
        if self._queue.full():
            raise QueueFullError(
                (
                    f"analysis queue is full: queue_limit={self._queue_limit}; "
                    "submission is preserved, retry later"
                ),
                field="queue",
            )

    def enqueue(self, job: AnalysisJob) -> None:
        self.ensure_capacity()
        if job.job_id in self._owned_ids:
            raise ValueError(f"job is already scheduled: {job.job_id!r}")
        self._owned_ids.add(job.job_id)
        try:
            self._queue.put_nowait(job.job_id)
        except asyncio.QueueFull as exc:
            self._owned_ids.discard(job.job_id)
            raise QueueFullError(
                "analysis queue is full; submission is preserved",
                field="queue",
            ) from exc

    async def _worker(self, index: int) -> None:
        del index
        while True:
            job_id = await self._queue.get()
            try:
                # Taking one item frees a queue slot: admit the next persisted
                # backlog job immediately, keeping the queue bounded.
                self._refill_from_backlog()
                if self._stopping:
                    job = self._store.get_job(job_id)
                    if job is not None and job.status is JobStatus.QUEUED:
                        self._store.mark_cancelled(
                            job_id, "executor stopped", utcnow()
                        )
                        self._notify(job_id)
                    self._owned_ids.discard(job_id)
                    continue
                job = self._store.get_job(job_id)
                if job is None or job.status is not JobStatus.QUEUED:
                    self._owned_ids.discard(job_id)
                    continue
                task = asyncio.create_task(
                    self._execute_job(job_id), name=f"lab3-job-{job_id}"
                )
                self._running[job_id] = task
                task.add_done_callback(
                    lambda _task, key=job_id: self._running.pop(key, None)
                )
                # wait() не пробрасывает исключения/cancel дочерней задачи.
                await asyncio.wait({task})
            finally:
                self._queue.task_done()

    async def _execute_job(self, job_id: str) -> None:
        job = self._store.get_job(job_id)
        if job is None:
            return
        started_at = utcnow()
        job = self._store.mark_running(job_id, started_at)
        if job.status is not JobStatus.RUNNING:
            return
        self._active_job_ids.add(job_id)
        adapter: AnalyzerAdapter | None = None
        cancel_event = threading.Event()
        future: asyncio.Future[Any] | None = None
        try:
            submission = self._store.get_submission(job.submission_id)
            if submission is None:
                self._finish_failed(
                    job_id, "submission_not_found", "submission disappeared"
                )
                return
            context = self._context_builder(submission)
            adapter = self._catalog.create(job.analyzer_id)
            bind_cancel_event(adapter, cancel_event)
            loop = asyncio.get_running_loop()

            def call() -> Any:
                if cancel_event.is_set():
                    raise AdapterCancelledError("job cancelled before analyze")
                return adapter.analyze(submission, context)

            assert self._pool is not None
            future = loop.run_in_executor(self._pool, call)
            try:
                report = await asyncio.wait_for(
                    asyncio.shield(future), timeout=job.timeout_s
                )
            except asyncio.TimeoutError:
                self._request_cancel(adapter, cancel_event, future)
                self._store.mark_timed_out(
                    job_id,
                    f"analysis exceeded timeout_s={job.timeout_s}",
                    utcnow(),
                )
                self._run_recorder.finish_run(
                    job.mlflow_run_id,
                    status=JobStatus.TIMED_OUT.value,
                    error="analysis_timeout",
                )
                return
            except asyncio.CancelledError:
                self._request_cancel(adapter, cancel_event, future)
                # Не await внутри отмены: синхронная запись не может быть
                # отменена повторно, а CancelledError пробрасывается выше.
                self._store.mark_cancelled(job_id, "cancelled by user", utcnow())
                self._run_recorder.finish_run(
                    job.mlflow_run_id,
                    status=JobStatus.CANCELLED.value,
                    error="cancelled",
                )
                raise
            except AdapterCancelledError as exc:
                self._store.mark_cancelled(job_id, exc.message, utcnow())
                self._run_recorder.finish_run(
                    job.mlflow_run_id,
                    status=JobStatus.CANCELLED.value,
                    error="cancelled",
                )
                return
            except ModelUnavailableError as exc:
                self._finish_failed(job_id, "model_unavailable", exc.message)
                return
            except InvalidModelResponseError as exc:
                self._finish_failed(job_id, "invalid_model_response", exc.message)
                return
            except AnalyzerNotFoundError as exc:
                self._finish_failed(job_id, "analyzer_not_found", exc.message)
                return
            except Exception as exc:  # noqa: BLE001 - граница job-а
                code = getattr(exc, "code", "adapter_error")
                self._finish_failed(job_id, code, str(exc))
                return

            try:
                valid_report = validate_model_report(report, job.analyzer_id)
            except InvalidModelResponseError as exc:
                self._finish_failed(
                    job_id, "invalid_model_response", exc.message
                )
                return

            self._store.mark_succeeded(
                job_id, valid_report, utcnow(), job.mlflow_run_id
            )
            self._run_recorder.finish_run(
                job.mlflow_run_id,
                status=JobStatus.SUCCEEDED.value,
                report=valid_report.model_dump(mode="json"),
            )
        finally:
            self._active_job_ids.discard(job_id)
            self._owned_ids.discard(job_id)
            if future is not None:
                future.add_done_callback(self._consume_future_exception)
            self._notify(job_id)

    def _finish_failed(self, job_id: str, code: str, message: str) -> None:
        self._store.mark_failed(job_id, code, message, utcnow())
        job = self._store.get_job(job_id)
        if job is not None:
            self._run_recorder.finish_run(
                job.mlflow_run_id, status=JobStatus.FAILED.value, error=code
            )

    @staticmethod
    def _consume_future_exception(future: asyncio.Future[Any]) -> None:
        try:
            future.exception()
        except BaseException:
            pass

    @staticmethod
    def _request_cancel(
        adapter: object,
        cancel_event: threading.Event,
        future: asyncio.Future[Any] | None,
    ) -> None:
        cancel_event.set()
        request_cancel(adapter)
        if future is not None:
            future.cancel()

    def _notify(self, job_id: str) -> None:
        event = self._done_events.get(job_id)
        if event is None:
            event = asyncio.Event()
            self._done_events[job_id] = event
        event.set()

    async def wait_finished(
        self, job_id: str, timeout: float | None = None
    ) -> AnalysisJob:
        job = self._store.get_job(job_id)
        if job is None:
            raise JobNotFoundError(
                f"job not found: {job_id!r}", field="job_id"
            )
        if job.status.terminal:
            return job
        event = self._done_events.get(job_id)
        if event is None:
            event = asyncio.Event()
            self._done_events[job_id] = event
        if timeout is None:
            await event.wait()
        else:
            await asyncio.wait_for(event.wait(), timeout=timeout)
        current = self._store.get_job(job_id)
        if current is None:  # pragma: no cover - защита от внешнего удаления
            raise JobNotFoundError(
                f"job not found after completion: {job_id!r}", field="job_id"
            )
        return current

    async def cancel(self, job_id: str) -> AnalysisJob:
        job = self._store.get_job(job_id)
        if job is None:
            raise JobNotFoundError(
                f"job not found: {job_id!r}", field="job_id"
            )
        if job.status.terminal:
            return job
        task = self._running.get(job_id)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.wait({task})
        else:
            # Отмена до старта: убираем из backlog/очереди, worker увидит
            # терминальный статус и пропустит job.
            try:
                self._backlog.remove(job_id)
            except ValueError:
                pass
            self._store.mark_cancelled(job_id, "cancelled before start", utcnow())
            self._run_recorder.finish_run(
                job.mlflow_run_id,
                status=JobStatus.CANCELLED.value,
                error="cancelled",
            )
            self._notify(job_id)
            self._owned_ids.discard(job_id)
            self._refill_from_backlog()
        current = self._store.get_job(job_id)
        if current is not None and not current.status.terminal:
            # Задача могла быть отменена до входа в _execute_job.
            self._store.mark_cancelled(job_id, "cancelled by user", utcnow())
            self._run_recorder.finish_run(
                job.mlflow_run_id,
                status=JobStatus.CANCELLED.value,
                error="cancelled",
            )
            self._notify(job_id)
            self._owned_ids.discard(job_id)
        if current is None:  # pragma: no cover
            raise JobNotFoundError(
                f"job not found after cancellation: {job_id!r}", field="job_id"
            )
        return self._store.get_job(job_id) or current

    async def stop(self) -> None:
        """Останавливает исполнитель, не оставляя неуправляемых задач."""

        if self._stopping:
            return
        self._stopping = True
        running = [task for task in self._running.values() if not task.done()]
        for task in running:
            task.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)
        workers = [task for task in self._workers if not task.done()]
        for task in workers:
            task.cancel()
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        self._workers.clear()

        while True:
            try:
                job_id = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            else:
                try:
                    job = self._store.get_job(job_id)
                    if job is not None and job.status is JobStatus.QUEUED:
                        self._store.mark_cancelled(
                            job_id, "executor stopped", utcnow()
                        )
                        self._run_recorder.finish_run(
                            job.mlflow_run_id,
                            status=JobStatus.CANCELLED.value,
                            error="executor_stopped",
                        )
                        self._notify(job_id)
                finally:
                    self._queue.task_done()

        # Страховка: задача могла быть отменена до входа в _execute_job.
        for job_id in list(self._active_job_ids):
            job = self._store.get_job(job_id)
            if job is not None and not job.status.terminal:
                self._store.mark_cancelled(
                    job_id, "executor stopped", utcnow()
                )
                self._notify(job_id)
        self._active_job_ids.clear()
        self._running.clear()

        # Persisted backlog, не попавший в очередь, тоже должен быть закрыт.
        while self._backlog:
            job_id = self._backlog.popleft()
            job = self._store.get_job(job_id)
            if job is not None and job.status is JobStatus.QUEUED:
                self._store.mark_cancelled(
                    job_id, "executor stopped", utcnow()
                )
                self._run_recorder.finish_run(
                    job.mlflow_run_id,
                    status=JobStatus.CANCELLED.value,
                    error="executor_stopped",
                )
                self._notify(job_id)
        self._owned_ids.clear()

        # Страховка для job, которые worker успел забрать из очереди в момент
        # остановки: ни одна queued-задача не должна остаться без владельца.
        for job in self._store.list_jobs():
            if job.status is JobStatus.QUEUED:
                self._store.mark_cancelled(
                    job.job_id, "executor stopped", utcnow()
                )
                self._run_recorder.finish_run(
                    job.mlflow_run_id,
                    status=JobStatus.CANCELLED.value,
                    error="executor_stopped",
                )
                self._notify(job.job_id)

        if self._pool is not None:
            pool = self._pool
            await asyncio.to_thread(
                pool.shutdown, wait=True, cancel_futures=True
            )
            self._pool = None
        self._started = False


__all__ = ["JobExecutor"]
