"""Адаптеры анализаторов: baseline, модель и управляемый тестовый адаптер."""

from __future__ import annotations

import threading
import time
from typing import Any, Protocol, runtime_checkable

from lab1.analysis.contracts import (
    AnalysisContext,
    AnalysisReport,
    ensure_report,
)
from lab1.analysis.registry import AnalyzerRegistry, build_default_registry
from lab1.analysis.service import AnalysisService
from lab1.exceptions import AnalyzerError
from lab1.models import Submission

from .errors import (
    AdapterCancelledError,
    InvalidModelResponseError,
    ModelUnavailableError,
)
from .models import AnalysisConfig


@runtime_checkable
class AnalyzerAdapter(Protocol):
    """Единый контракт baseline и модельного адаптера.

    Исполнитель заданий ничего не знает о конкретной модели: он вызывает
    только ``analyze`` и, если адаптер это поддерживает, ``request_cancel``.
    """

    analyzer_id: str
    analyzer_version: str
    model_version: str
    prompt_version: str | None
    batch_size: int

    def analyze(
        self, submission: Submission, context: AnalysisContext
    ) -> AnalysisReport: ...


def bind_cancel_event(adapter: object, event: threading.Event) -> None:
    method = getattr(adapter, "bind_cancel_event", None)
    if callable(method):
        method(event)


def request_cancel(adapter: object) -> None:
    method = getattr(adapter, "request_cancel", None)
    if callable(method):
        method()


class ServiceAnalyzerAdapter:
    """Адаптер над синхронным ``AnalysisService`` из ЛР1.

    Baseline и внешняя модель используют один и тот же сервис и один и тот же
    контракт отчёта. Меняется только фабрика анализатора.
    """

    def __init__(
        self,
        service: AnalysisService,
        analyzer_id: str,
        analyzer_version: str,
        *,
        model_version: str,
        prompt_version: str | None = None,
        batch_size: int = 1,
    ) -> None:
        self._service = service
        self.analyzer_id = analyzer_id
        self.analyzer_version = analyzer_version
        self.model_version = model_version
        self.prompt_version = prompt_version
        self.batch_size = batch_size

    def analyze(
        self, submission: Submission, context: AnalysisContext
    ) -> AnalysisReport:
        reports = self._service.analyze(
            submission, context, analyzer_ids=(self.analyzer_id,)
        )
        report = ensure_report(reports[0])
        metadata = dict(report.metadata)
        metadata.setdefault("model_version", self.model_version)
        metadata.setdefault("batch_size", self.batch_size)
        if self.prompt_version is not None:
            metadata.setdefault("prompt_version", self.prompt_version)
        return report.model_copy(update={"metadata": metadata})


class ModelGate:
    """Общий ограничитель для всех job, обращающихся к одной модели."""

    def __init__(self, max_concurrent_calls: int) -> None:
        if max_concurrent_calls < 1:
            raise ValueError("max_concurrent_calls must be positive")
        self.max_concurrent_calls = max_concurrent_calls
        self._slots = threading.BoundedSemaphore(max_concurrent_calls)
        self._lock = threading.Lock()
        self._active = 0
        self._max_active = 0

    @property
    def active_calls(self) -> int:
        with self._lock:
            return self._active

    @property
    def max_active_calls(self) -> int:
        with self._lock:
            return self._max_active

    def acquire(self, cancel_event: threading.Event) -> None:
        while True:
            if cancel_event.is_set():
                raise AdapterCancelledError("model call cancelled before start")
            if self._slots.acquire(timeout=0.01):
                with self._lock:
                    self._active += 1
                    self._max_active = max(self._max_active, self._active)
                return

    def release(self) -> None:
        with self._lock:
            self._active -= 1
        self._slots.release()


class GuardedModelAdapter:
    """Ограничивает число одновременных обращений к модельному адаптеру.

    Семафор потоковый, потому что ``analyze`` синхронный и вызывается в
    executor-потоке. Ожидание семафора периодически проверяет cancel-event,
    чтобы отмена не застревала за уже занятыми слотами. Все job одного
    каталога делят один ``ModelGate``.
    """

    def __init__(
        self,
        inner: AnalyzerAdapter,
        *,
        max_concurrent_calls: int | None = None,
        gate: ModelGate | None = None,
    ) -> None:
        self._inner = inner
        if gate is None:
            if max_concurrent_calls is None:
                raise ValueError("either gate or max_concurrent_calls is required")
            gate = ModelGate(max_concurrent_calls)
        self._gate = gate
        self._cancel_event = threading.Event()
        self.analyzer_id = inner.analyzer_id
        self.analyzer_version = inner.analyzer_version
        self.model_version = inner.model_version
        self.prompt_version = inner.prompt_version
        self.batch_size = inner.batch_size

    @property
    def gate(self) -> ModelGate:
        return self._gate

    @property
    def active_calls(self) -> int:
        return self._gate.active_calls

    @property
    def max_active_calls(self) -> int:
        return self._gate.max_active_calls

    def bind_cancel_event(self, event: threading.Event) -> None:
        self._cancel_event = event
        bind_cancel_event(self._inner, event)

    def request_cancel(self) -> None:
        self._cancel_event.set()
        request_cancel(self._inner)

    def analyze(
        self, submission: Submission, context: AnalysisContext
    ) -> AnalysisReport:
        self._gate.acquire(self._cancel_event)
        try:
            if self._cancel_event.is_set():
                raise AdapterCancelledError("model call cancelled")
            return self._inner.analyze(submission, context)
        finally:
            self._gate.release()

    def analyze_batch(
        self,
        submissions: list[Submission],
        context: AnalysisContext,
    ) -> list[AnalysisReport]:
        """Batch-режим с фиксированным размером пакета из конфигурации."""

        reports: list[AnalysisReport] = []
        for start in range(0, len(submissions), self.batch_size):
            chunk = submissions[start : start + self.batch_size]
            reports.extend(self.analyze(item, context) for item in chunk)
        return reports


class ControllableTestAdapter:
    """Медленный адаптер для детерминированных тестов.

    Умеет:
    - блокироваться до ``release()`` (управляемая задержка);
    - завершаться ошибкой;
    - зависать до отмены/тайм-аута;
    - считать одновременно активные вызовы.
    """

    def __init__(
        self,
        analyzer_id: str = "test-slow",
        *,
        analyzer_version: str = "1.0-test",
        model_version: str = "test-model",
        prompt_version: str | None = None,
        batch_size: int = 1,
        delay_s: float = 0.0,
        block: bool = False,
        error: BaseException | None = None,
    ) -> None:
        self.analyzer_id = analyzer_id
        self.analyzer_version = analyzer_version
        self.model_version = model_version
        self.prompt_version = prompt_version
        self.batch_size = batch_size
        self._delay_s = delay_s
        self._block = block
        self._error = error
        self._release = threading.Event()
        self._started = threading.Event()
        self._finished = threading.Event()
        self._cancel_event = threading.Event()
        self._cancel_requested = threading.Event()
        self._condition = threading.Condition()
        self._lock = threading.Lock()
        self._active = 0
        self._max_active = 0
        self._started_count = 0
        self._finished_count = 0
        self._calls: list[str] = []

    @property
    def started_event(self) -> threading.Event:
        return self._started

    @property
    def finished_event(self) -> threading.Event:
        return self._finished

    @property
    def started_count(self) -> int:
        with self._lock:
            return self._started_count

    @property
    def finished_count(self) -> int:
        with self._lock:
            return self._finished_count

    @property
    def active_calls(self) -> int:
        with self._lock:
            return self._active

    @property
    def max_active_calls(self) -> int:
        with self._lock:
            return self._max_active

    @property
    def calls(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._calls)

    def release(self) -> None:
        self._release.set()
        with self._condition:
            self._condition.notify_all()

    def reset_release(self) -> None:
        self._release.clear()

    def wait_for_started(self, count: int = 1, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._started_count < count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def bind_cancel_event(self, event: threading.Event) -> None:
        self._cancel_event = event

    def request_cancel(self) -> None:
        self._cancel_requested.set()
        self._release.set()
        with self._condition:
            self._condition.notify_all()

    def _cancelled(self) -> bool:
        return self._cancel_requested.is_set() or self._cancel_event.is_set()

    def analyze(
        self, submission: Submission, context: AnalysisContext
    ) -> AnalysisReport:
        with self._lock:
            self._active += 1
            self._max_active = max(self._max_active, self._active)
            self._started_count += 1
            self._calls.append(submission.submission_id)
        self._started.set()
        with self._condition:
            self._condition.notify_all()
        try:
            self._wait_if_needed()
            if self._cancelled():
                raise AdapterCancelledError(
                    f"adapter {self.analyzer_id!r} cancelled"
                )
            if self._error is not None:
                raise self._error
            return AnalysisReport(
                analyzer_id=self.analyzer_id,
                analyzer_version=self.analyzer_version,
                submission_id=submission.submission_id,
                assignment_id=submission.assignment_id,
                score=1.0,
                similarity=None,
                rubric_feedback=(
                    f"Controllable adapter {self.analyzer_id!r} completed "
                    f"submission={submission.submission_id}."
                ),
                evidence=(),
                metadata={
                    "model_version": self.model_version,
                    "batch_size": self.batch_size,
                    "adapter": type(self).__name__,
                },
            )
        finally:
            with self._lock:
                self._active -= 1
                self._finished_count += 1
            with self._condition:
                self._condition.notify_all()
            self._finished.set()

    def _wait_if_needed(self) -> None:
        if not self._block and self._delay_s <= 0:
            return
        deadline = time.monotonic() + self._delay_s
        while True:
            if self._cancelled():
                return
            if self._release.is_set():
                return
            if not self._block and time.monotonic() >= deadline:
                return
            self._release.wait(0.01)


class RelabeledAdapter:
    """Меняет идентичность отчёта, не меняя контракт выполнения.

    Используется для демонстрации: baseline и «внешняя» модель проходят через
    один и тот же сервис, но маркируются разными analyzer/model версиями.
    """

    def __init__(
        self,
        inner: AnalyzerAdapter,
        *,
        analyzer_id: str,
        analyzer_version: str,
        model_version: str,
        prompt_version: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        self._inner = inner
        self.analyzer_id = analyzer_id
        self.analyzer_version = analyzer_version
        self.model_version = model_version
        self.prompt_version = prompt_version
        self.batch_size = batch_size or inner.batch_size

    def bind_cancel_event(self, event: threading.Event) -> None:
        bind_cancel_event(self._inner, event)

    def request_cancel(self) -> None:
        request_cancel(self._inner)

    def analyze(
        self, submission: Submission, context: AnalysisContext
    ) -> AnalysisReport:
        report = self._inner.analyze(submission, context)
        metadata = dict(report.metadata)
        metadata["model_version"] = self.model_version
        metadata["batch_size"] = self.batch_size
        if self.prompt_version is not None:
            metadata["prompt_version"] = self.prompt_version
        return report.model_copy(
            update={
                "analyzer_id": self.analyzer_id,
                "analyzer_version": self.analyzer_version,
                "metadata": metadata,
            }
        )


class FailingModelAdapter:
    """Адаптер, который всегда возвращает конкретную ошибку модели."""

    def __init__(
        self,
        analyzer_id: str,
        *,
        error: BaseException,
        analyzer_version: str = "1.0-test",
        model_version: str = "test-model",
        prompt_version: str | None = None,
        batch_size: int = 1,
    ) -> None:
        self.analyzer_id = analyzer_id
        self.analyzer_version = analyzer_version
        self.model_version = model_version
        self.prompt_version = prompt_version
        self.batch_size = batch_size
        self._error = error

    def analyze(
        self, submission: Submission, context: AnalysisContext
    ) -> AnalysisReport:
        raise self._error


class InvalidReportAdapter:
    """Возвращает объект, не являющийся ``AnalysisReport``."""

    def __init__(self, analyzer_id: str = "invalid-report", **_: Any) -> None:
        self.analyzer_id = analyzer_id
        self.analyzer_version = "1.0-test"
        self.model_version = "test-model"
        self.prompt_version = None
        self.batch_size = 1

    def analyze(
        self, submission: Submission, context: AnalysisContext
    ) -> AnalysisReport:
        return {"not": "a report"}  # type: ignore[return-value]


def build_baseline_adapter(
    config: AnalysisConfig,
    *,
    analyzer_id: str = "model-stub",
    analyzer_version: str = "1.0.0",
    model_version: str = "stub-v1",
    max_concurrent_calls: int = 2,
    gate: ModelGate | None = None,
) -> GuardedModelAdapter:
    pipeline = config.pipeline_config()
    registry = build_default_registry(pipeline)
    service = AnalysisService(registry)
    inner = ServiceAnalyzerAdapter(
        service,
        analyzer_id,
        analyzer_version,
        model_version=model_version,
        prompt_version=config.prompt_version,
        batch_size=config.batch_size,
    )
    return GuardedModelAdapter(
        inner,
        max_concurrent_calls=max_concurrent_calls,
        gate=gate,
    )


def build_length_adapter() -> ServiceAnalyzerAdapter:
    registry = AnalyzerRegistry()
    from lab1.analysis.length import LengthAnalyzer

    registry.register(LengthAnalyzer.analyzer_id, LengthAnalyzer)
    service = AnalysisService(registry)
    return ServiceAnalyzerAdapter(
        service,
        LengthAnalyzer.analyzer_id,
        LengthAnalyzer.analyzer_version,
        model_version="none",
        batch_size=1,
    )


def validate_model_report(report: object, analyzer_id: str) -> AnalysisReport:
    """Проверяет ответ модели; невалидный ответ — отдельный код ошибки."""

    try:
        valid = ensure_report(report)
    except AnalyzerError as exc:
        raise InvalidModelResponseError(
            f"model returned an invalid report: {exc.message}",
            field="report",
        ) from exc
    if valid.analyzer_id != analyzer_id:
        raise InvalidModelResponseError(
            (
                f"model returned report for {valid.analyzer_id!r}, "
                f"expected {analyzer_id!r}"
            ),
            field="analyzer_id",
        )
    if not valid.analyzer_version.strip():
        raise InvalidModelResponseError(
            "model returned an empty analyzer_version",
            field="analyzer_version",
        )
    return valid


# Явные алиасы для читаемости тестов и отчёта.
BASELINE_ANALYZER_ID = "model-stub"
EXTERNAL_ANALYZER_ID = "model-external"


__all__ = [
    "AnalyzerAdapter",
    "BASELINE_ANALYZER_ID",
    "ControllableTestAdapter",
    "EXTERNAL_ANALYZER_ID",
    "FailingModelAdapter",
    "GuardedModelAdapter",
    "InvalidReportAdapter",
    "InvalidModelResponseError",
    "ModelGate",
    "ModelUnavailableError",
    "RelabeledAdapter",
    "ServiceAnalyzerAdapter",
    "bind_cancel_event",
    "build_baseline_adapter",
    "build_length_adapter",
    "request_cancel",
    "validate_model_report",
]
