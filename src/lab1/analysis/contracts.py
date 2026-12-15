"""Контракты анализаторов: Protocol, контекст и отчёт."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    field_serializer,
    field_validator,
    model_validator,
)

from ..assignments import Assignment
from ..exceptions import AnalyzerContractError
from ..models import Submission


class Evidence(BaseModel):
    """Диапазон строк исходного содержимого.

    ``source`` указывает, к какому исходному полю относится диапазон.
    Номера строк начинаются с 1 и относятся к исходному контенту до любых
    преобразований.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Literal["text", "code"]
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    snippet: StrictStr = ""

    @model_validator(mode="after")
    def _range_is_ordered(self) -> "Evidence":
        if self.line_end < self.line_start:
            raise ValueError("line_end must be greater than or equal to line_start")
        return self


class AnalysisReport(BaseModel):
    """Результат работы анализатора.

    Обязательные поля ``analyzer_id`` и ``analyzer_version`` позволяют
    воспроизвести, какой именно анализатор и какая его версия дали результат.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    analyzer_id: StrictStr = Field(min_length=1)
    analyzer_version: StrictStr = Field(min_length=1)
    submission_id: StrictStr = Field(min_length=1)
    assignment_id: StrictStr = Field(min_length=1)
    score: float | None = None
    similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    rubric_feedback: StrictStr = Field(min_length=1)
    evidence: tuple[Evidence, ...] = ()
    metadata: Mapping[str, Any] = Field(default_factory=dict)

    @field_validator("metadata", mode="after")
    @classmethod
    def _freeze_metadata(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return MappingProxyType(dict(value))

    @field_serializer("metadata")
    def _serialize_metadata(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return dict(value)


def ensure_report(report: object) -> AnalysisReport:
    """Проверяет, что анализатор вернул именно ``AnalysisReport``."""

    if not isinstance(report, AnalysisReport):
        raise AnalyzerContractError(
            "analyzer returned an object that is not an AnalysisReport "
            "(analyzer_id/analyzer_version required)",
            field="analyzer_id",
        )
    return report


@dataclass(frozen=True)
class AnalysisContext:
    """Контекст анализа: требования задания и имя источника."""

    assignment: Assignment
    source_name: str = "unknown"


class Analyzer(Protocol):
    """Структурный контракт анализатора.

    Наследование не требуется: достаточно метода ``analyze`` с совместимой
    сигнатурой. Это позволяет подключать сторонние классы без изменения
    центрального сервиса.
    """

    def analyze(
        self, submission: Submission, context: AnalysisContext
    ) -> AnalysisReport: ...
