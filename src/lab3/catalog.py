"""Каталог анализаторов и расчёт их config_hash."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .adapters import (
    AnalyzerAdapter,
    ModelGate,
    RelabeledAdapter,
    build_baseline_adapter,
    build_length_adapter,
)
from .errors import AnalyzerNotFoundError
from .models import AnalysisConfig, canonical_json


@dataclass(frozen=True)
class AnalyzerSpec:
    """Описание анализатора, участвующего в постановке job."""

    analyzer_id: str
    factory: Callable[[], AnalyzerAdapter]
    analyzer_version: str = "1.0.0"
    model_version: str = "none"
    prompt_version: str | None = None
    batch_size: int = 1
    cpu_bound: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if not self.analyzer_id.strip():
            raise ValueError("analyzer_id must not be blank")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")


class AnalyzerCatalog:
    """Явный каталог фабрик адаптеров.

    ``config_hash`` зависит от базовой конфигурации, analyzer_id, версии
    модели/промпта и размера пакета. Одинаковые параметры дают одинаковый
    hash после рестарта.
    """

    def __init__(
        self,
        specs: Mapping[str, AnalyzerSpec],
        *,
        base_config: AnalysisConfig,
    ) -> None:
        self._specs = dict(specs)
        self._base_config = base_config

    @property
    def base_config(self) -> AnalysisConfig:
        return self._base_config

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def get(self, analyzer_id: str) -> AnalyzerSpec:
        try:
            return self._specs[analyzer_id]
        except KeyError as exc:
            raise AnalyzerNotFoundError(
                f"analyzer is not registered: {analyzer_id!r}",
                field="analyzer_id",
            ) from exc

    def create(self, analyzer_id: str) -> AnalyzerAdapter:
        spec = self.get(analyzer_id)
        adapter = spec.factory()
        if not callable(getattr(adapter, "analyze", None)):
            raise AnalyzerNotFoundError(
                f"factory for {analyzer_id!r} did not return an adapter",
                field="analyzer_id",
            )
        return adapter

    def config_hash(self, analyzer_id: str) -> str:
        spec = self.get(analyzer_id)
        payload: dict[str, Any] = {
            "base": self._base_config.canonical(),
            "analyzer_id": spec.analyzer_id,
            "analyzer_version": spec.analyzer_version,
            "model_version": spec.model_version,
            "prompt_version": spec.prompt_version,
            "batch_size": spec.batch_size,
            "cpu_bound": spec.cpu_bound,
        }
        return hashlib.sha256(
            canonical_json(payload).encode("utf-8")
        ).hexdigest()

    def metadata(self, analyzer_id: str) -> dict[str, Any]:
        spec = self.get(analyzer_id)
        return {
            "analyzer_id": spec.analyzer_id,
            "analyzer_version": spec.analyzer_version,
            "model_version": spec.model_version,
            "prompt_version": spec.prompt_version,
            "batch_size": spec.batch_size,
            "config_hash": self.config_hash(analyzer_id),
        }


def build_default_catalog(config: AnalysisConfig) -> AnalyzerCatalog:
    """Baseline, «внешняя» модель и локальный length-анализатор."""

    gate = ModelGate(config.max_model_concurrency)

    def baseline() -> AnalyzerAdapter:
        return build_baseline_adapter(
            config,
            analyzer_id="model-stub",
            analyzer_version="1.0.0",
            model_version="stub-v1",
            gate=gate,
        )

    def external() -> AnalyzerAdapter:
        inner = build_baseline_adapter(
            config,
            analyzer_id="model-stub",
            analyzer_version="1.0.0",
            model_version=config.model_version,
            gate=gate,
        )
        return RelabeledAdapter(
            inner,
            analyzer_id="model-external",
            analyzer_version="1.0.0",
            model_version=config.model_version,
            prompt_version=config.prompt_version,
            batch_size=config.batch_size,
        )

    specs = {
        "length": AnalyzerSpec(
            analyzer_id="length",
            factory=build_length_adapter,
            analyzer_version="1.0.0",
            model_version="none",
            batch_size=1,
            description="Локальный анализатор непустых строк.",
        ),
        "model-stub": AnalyzerSpec(
            analyzer_id="model-stub",
            factory=baseline,
            analyzer_version="1.0.0",
            model_version="stub-v1",
            prompt_version=config.prompt_version,
            batch_size=config.batch_size,
            cpu_bound=False,
            description="Детерминированная baseline-модель.",
        ),
        "model-external": AnalyzerSpec(
            analyzer_id="model-external",
            factory=external,
            analyzer_version="1.0.0",
            model_version=config.model_version,
            prompt_version=config.prompt_version,
            batch_size=config.batch_size,
            cpu_bound=False,
            description="Тот же контракт, внешний/будущий модельный адаптер.",
        ),
    }
    return AnalyzerCatalog(specs, base_config=config)
