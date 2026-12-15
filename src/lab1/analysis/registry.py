"""Реестр фабрик анализаторов."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from ..config import PipelineConfig
from ..exceptions import AnalyzerContractError, AnalyzerNotFoundError
from ..feedback import BaselineFeedbackBuilder, LocalInputPreparer
from .ai_declaration import AIDeclarationAnalyzer
from .contracts import Analyzer
from .length import LengthAnalyzer
from .model_stub import ModelStubAnalyzer
from .requirements import RequirementsAnalyzer
from .template import TemplateAnalyzer

AnalyzerFactory = Callable[[], Analyzer]


class AnalyzerRegistry:
    """Явный реестр фабрик.

    Хранит не экземпляры, а фабрики. Сервис получает новый экземпляр
    анализатора на каждый вызов, поэтому состояние одного анализатора не
    влияет на другой.
    """

    def __init__(
        self, factories: Mapping[str, AnalyzerFactory] | None = None
    ) -> None:
        self._factories: dict[str, AnalyzerFactory] = dict(factories or {})

    def register(
        self,
        analyzer_id: str,
        factory: AnalyzerFactory,
        *,
        replace: bool = False,
    ) -> None:
        if not analyzer_id.strip():
            raise ValueError("analyzer_id must not be blank")
        if not callable(factory):
            raise TypeError("factory must be callable")
        if analyzer_id in self._factories and not replace:
            raise ValueError(f"analyzer already registered: {analyzer_id!r}")
        self._factories[analyzer_id] = factory

    def create(self, analyzer_id: str) -> Analyzer:
        try:
            factory = self._factories[analyzer_id]
        except KeyError as exc:
            raise AnalyzerNotFoundError(
                f"analyzer is not registered: {analyzer_id!r}",
                field="analyzer_id",
            ) from exc

        analyzer = factory()
        if not callable(getattr(analyzer, "analyze", None)):
            raise AnalyzerContractError(
                f"factory for {analyzer_id!r} did not return an Analyzer",
                field="analyzer_id",
            )
        return analyzer

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))

    def __contains__(self, analyzer_id: object) -> bool:
        return analyzer_id in self._factories


def build_default_registry(
    config: PipelineConfig | None = None,
) -> AnalyzerRegistry:
    """Создаёт новый реестр с базовыми анализаторами.

    При передаче ``config`` дополнительно регистрируются локальный анализатор
    требований и stub модели. Глобального реестра нет: каждый вызов возвращает
    независимый экземпляр.
    """

    registry = AnalyzerRegistry()
    registry.register(LengthAnalyzer.analyzer_id, LengthAnalyzer)
    registry.register(TemplateAnalyzer.analyzer_id, TemplateAnalyzer)
    registry.register(AIDeclarationAnalyzer.analyzer_id, AIDeclarationAnalyzer)

    if config is not None:
        registry.register(
            RequirementsAnalyzer.analyzer_id,
            lambda: RequirementsAnalyzer(),
        )
        registry.register(
            ModelStubAnalyzer.analyzer_id,
            lambda: ModelStubAnalyzer(
                config=config,
                preparer=LocalInputPreparer(config),
                feedback=BaselineFeedbackBuilder(),
            ),
        )

    return registry
