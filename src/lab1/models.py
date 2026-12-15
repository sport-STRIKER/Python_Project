"""Pydantic-модели домена.

Модели иммутабельны (``frozen=True``), запрещают неизвестные поля
(``extra="forbid"``) и валидируют типы, временную зону и AI-декларацию.
"""

from __future__ import annotations

from typing import Any

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    field_validator,
)


class AIDeclaration(BaseModel):
    """Декларация использования AI.

    ``used`` — строгий bool. ``tools`` — кортеж непустых строк. ``details``
    может быть пустым: полноту декларации проверяет отдельный анализатор,
    а не модель приёма.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    used: StrictBool
    tools: tuple[StrictStr, ...] = ()
    details: StrictStr = ""

    @field_validator("tools")
    @classmethod
    def _tools_must_not_contain_blank_items(
        cls, value: tuple[str, ...]
    ) -> tuple[str, ...]:
        for item in value:
            if not item.strip():
                raise ValueError("tool names must not be blank")
        return value


class SubmissionContent(BaseModel):
    """Исходное содержимое сдачи: текст и код хранятся раздельно."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: StrictStr
    code: StrictStr


class Submission(BaseModel):
    """Одна версия сдачи.

    ``submission_id`` уникален для версии работы. Новая версия получает новый
    идентификатор. Модель не содержит методов чтения stdin, HTTP или файлов.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    submission_id: StrictStr = Field(min_length=1)
    assignment_id: StrictStr = Field(min_length=1)
    student_id: StrictStr = Field(min_length=1)
    submitted_at: AwareDatetime
    content: SubmissionContent
    ai_declaration: AIDeclaration

    @field_validator("submission_id", "assignment_id", "student_id")
    @classmethod
    def _identifiers_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("identifier must not be blank")
        return value

    def to_domain_dict(self) -> dict[str, Any]:
        """Возвращает JSON-совместимое представление для хеширования и отчётов."""

        return self.model_dump(mode="json")
