"""Конфигурация режима ML/LLM и детерминированный baseline."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class AnalysisMode(str, Enum):
    ML = "ml"
    LLM = "llm"


class RecordLike(Protocol):
    """Структурный минимум записи, необходимый baseline-модели."""

    submission_id: str
    assignment_id: str
    text: str
    code: str
    features: Mapping[str, float]


@dataclass(frozen=True)
class PipelineConfig:
    """Конфигурация режима обработки.

    Для LLM обязательна версия шаблона запроса, для ML — версия схемы
    признаков. ``config_hash`` детерминированно фиксирует конфигурацию.
    """

    mode: AnalysisMode
    prompt_template_version: str | None = None
    feature_schema_version: str | None = None
    baseline_version: str = "baseline-v1"

    def __post_init__(self) -> None:
        try:
            mode = AnalysisMode(self.mode)
        except ValueError as exc:
            raise ValueError(f"unsupported analysis mode: {self.mode!r}") from exc
        object.__setattr__(self, "mode", mode)

        if not self.baseline_version.strip():
            raise ValueError("baseline_version must not be blank")

        if mode is AnalysisMode.LLM:
            if not self.prompt_template_version or not self.prompt_template_version.strip():
                raise ValueError(
                    "prompt_template_version is required for LLM mode"
                )
            if self.feature_schema_version is not None:
                raise ValueError(
                    "feature_schema_version is not used in LLM mode"
                )
        if mode is AnalysisMode.ML:
            if not self.feature_schema_version or not self.feature_schema_version.strip():
                raise ValueError(
                    "feature_schema_version is required for ML mode"
                )
            if self.prompt_template_version is not None:
                raise ValueError(
                    "prompt_template_version is not used in ML mode"
                )

    def canonical(self) -> dict[str, str | None]:
        return {
            "mode": self.mode.value,
            "prompt_template_version": self.prompt_template_version,
            "feature_schema_version": self.feature_schema_version,
            "baseline_version": self.baseline_version,
        }

    @property
    def config_hash(self) -> str:
        payload = json.dumps(
            self.canonical(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BaselineResult:
    mode: AnalysisMode
    label: str
    score: float | None
    config_hash: str
    explanation: str


class BaselineModel:
    """Детерминированная заглушка модели.

    Не использует случайность, время или внешние сервисы. Одинаковый вход и
    одинаковая конфигурация дают одинаковый результат.
    """

    def __init__(self, config: PipelineConfig) -> None:
        self._config = config

    @property
    def config(self) -> PipelineConfig:
        return self._config

    def predict(self, record: RecordLike) -> BaselineResult:
        feature_names = ",".join(sorted(record.features)) or "none"
        explanation = (
            f"deterministic {self._config.mode.value} baseline; "
            f"submission={record.submission_id}; features={feature_names}"
        )
        return BaselineResult(
            mode=self._config.mode,
            label="baseline",
            score=None,
            config_hash=self._config.config_hash,
            explanation=explanation,
        )
