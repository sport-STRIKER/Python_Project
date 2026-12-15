"""Доменные исключения лабораторной работы.

Каждое исключение содержит машинно-читаемые поля ``code``, ``field`` и
``message``. Исключения не зависят от HTTP-статусов, ORM или CLI.
"""

from __future__ import annotations

from typing import Any


class LabError(Exception):
    """Базовое исключение домена с машинно-читаемым контрактом."""

    code: str = "lab_error"

    def __init__(
        self,
        message: str,
        *,
        field: str = "$",
        code: str | None = None,
        line: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.field = field
        self.code = code if code is not None else type(self).code
        self.line = line

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "field": self.field,
            "message": self.message,
        }
        if self.line is not None:
            payload["line"] = self.line
        return payload


class SubmissionError(LabError):
    """Базовый класс ошибок приёма сдачи."""

    code = "submission_error"


class SubmissionFormatError(SubmissionError):
    """Ошибка синтаксического разбора JSON-строки."""

    code = "submission_format_error"


class SubmissionSchemaError(SubmissionError):
    """Ошибка схемы: отсутствующее поле, неверный тип или неизвестное поле."""

    code = "submission_schema_error"


class SubmissionConflictError(SubmissionError):
    """Конфликт идентификатора: тот же submission_id с другим содержимым."""

    code = "submission_conflict"


class AssignmentNotFoundError(LabError):
    """Запрошенное задание отсутствует в каталоге."""

    code = "assignment_not_found"


class AnalyzerError(LabError):
    """Базовый класс ошибок анализа."""

    code = "analyzer_error"


class AnalyzerNotFoundError(AnalyzerError):
    """Анализатор не зарегистрирован в реестре."""

    code = "analyzer_not_found"


class AnalyzerContractError(AnalyzerError):
    """Анализатор вернул отчёт, нарушающий контракт."""

    code = "analyzer_contract_error"


class AnalyzerExecutionError(AnalyzerError):
    """Ошибка во время выполнения конкретного анализатора."""

    code = "analyzer_execution_error"
