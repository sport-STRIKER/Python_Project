"""Доменные ошибки ЛР3.

Коды намеренно разделены: переполнение очереди, тайм-аут, недоступность
модели и невалидный ответ модели — это разные ситуации с разными решениями
на уровне API и эксплуатации.
"""

from __future__ import annotations

from typing import Any


class Lab3Error(Exception):
    """Базовая ошибка с машинно-читаемым кодом."""

    code = "lab3_error"
    http_status = 400

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        field: str = "$",
        http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code if code is not None else type(self).code
        self.field = field
        if http_status is not None:
            self.http_status = http_status

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "field": self.field,
            "message": self.message,
        }


class QueueFullError(Lab3Error):
    """Очередь ожидания заполнена; job не создаётся."""

    code = "queue_full"
    http_status = 429


class ExecutorStoppedError(Lab3Error):
    """Исполнитель уже остановлен и не принимает задания."""

    code = "executor_stopped"
    http_status = 503


class JobNotFoundError(Lab3Error):
    code = "job_not_found"
    http_status = 404


class SubmissionNotFoundError(Lab3Error):
    code = "submission_not_found"
    http_status = 404


class IdempotencyConflictError(Lab3Error):
    """Один и тот же ключ передан с другой нагрузкой."""

    code = "idempotency_conflict"
    http_status = 409


class AnalyzerNotFoundError(Lab3Error):
    code = "analyzer_not_found"
    http_status = 400


class ModelUnavailableError(Lab3Error):
    """Внешняя модель/провайдер недоступны."""

    code = "model_unavailable"
    http_status = 503


class InvalidModelResponseError(Lab3Error):
    """Модель вернула ответ, нарушающий контракт."""

    code = "invalid_model_response"
    http_status = 502


class AdapterCancelledError(Lab3Error):
    """Адаптер остановлен по запросу отмены."""

    code = "cancelled"
    http_status = 409


class AuthenticationError(Lab3Error):
    code = "authentication_error"
    http_status = 401


class AccessDeniedError(Lab3Error):
    """Объект существует, но недоступен принципалу.

    В HTTP слой намеренно превращает её в 404, чтобы не раскрывать факт
    существования чужой сдачи.
    """

    code = "access_denied"
    http_status = 404
