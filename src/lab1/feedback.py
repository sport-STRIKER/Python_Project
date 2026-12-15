"""Интерфейсы подготовки входа модели и формирования feedback."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from .config import AnalysisMode, BaselineResult, PipelineConfig
from .models import Submission

PROMPT_TEMPLATE_VERSION = "prompt-v1"
FEATURE_SCHEMA_VERSION = "features-v1"
PROMPT_TEMPLATE = (
    "Assignment: {title}\n"
    "Student text:\n{text}\n"
    "Student code:\n{code}\n"
    "Return a JSON object with fields score and feedback."
)


@dataclass(frozen=True)
class ModelInput:
    """Подготовленный вход модели.

    Исходные ``text``/``code`` и вычисленные ``features`` разделены. Для LLM
    фиксируется версия шаблона запроса, для ML — версия схемы признаков.
    """

    submission_id: str
    assignment_id: str
    text: str
    code: str
    features: Mapping[str, float]
    prompt: str | None
    prompt_template_version: str | None
    feature_schema_version: str | None


class InputPreparer(Protocol):
    """Порт подготовки входа модели."""

    def prepare(self, submission: Submission, context: object) -> ModelInput: ...


class FeedbackBuilder(Protocol):
    """Порт формирования текстового feedback."""

    def build(self, result: BaselineResult) -> str: ...


def _non_empty_lines(value: str) -> int:
    return sum(1 for line in value.splitlines() if line.strip())


class LocalInputPreparer:
    """Локальная подготовка входа без вызова внешней модели."""

    def __init__(self, config: PipelineConfig) -> None:
        self._config = config

    def prepare(self, submission: Submission, context: object) -> ModelInput:
        assignment_title = getattr(
            getattr(context, "assignment", None), "title", submission.assignment_id
        )
        features: dict[str, float] = {}
        prompt: str | None = None

        if self._config.mode is AnalysisMode.ML:
            features = {
                "text_chars": float(len(submission.content.text)),
                "code_chars": float(len(submission.content.code)),
                "text_non_empty_lines": float(
                    _non_empty_lines(submission.content.text)
                ),
                "code_non_empty_lines": float(
                    _non_empty_lines(submission.content.code)
                ),
            }
        else:
            prompt = PROMPT_TEMPLATE.format(
                title=assignment_title,
                text=submission.content.text,
                code=submission.content.code,
            )

        return ModelInput(
            submission_id=submission.submission_id,
            assignment_id=submission.assignment_id,
            text=submission.content.text,
            code=submission.content.code,
            features=features,
            prompt=prompt,
            prompt_template_version=(
                self._config.prompt_template_version
                if self._config.mode is AnalysisMode.LLM
                else None
            ),
            feature_schema_version=(
                self._config.feature_schema_version
                if self._config.mode is AnalysisMode.ML
                else None
            ),
        )


class BaselineFeedbackBuilder:
    """Детерминированное текстовое пояснение к baseline-результату."""

    def build(self, result: BaselineResult) -> str:
        return (
            f"Baseline mode={result.mode.value}, label={result.label}, "
            f"score={result.score}. {result.explanation}."
        )
