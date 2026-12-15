"""Центральный сервис анализа."""

from __future__ import annotations

from collections.abc import Sequence

from ..exceptions import (
    AnalyzerContractError,
    AnalyzerError,
    AnalyzerExecutionError,
)
from ..models import Submission
from .contracts import AnalysisContext, AnalysisReport, ensure_report
from .registry import AnalyzerRegistry


class AnalysisService:
    """Центральный сервис анализа.

    Выбор анализатора выполняется только через ``AnalyzerRegistry``. В коде
    сервиса нет ветвлений по конкретным классам анализаторов.
    """

    def __init__(self, registry: AnalyzerRegistry) -> None:
        self._registry = registry

    @property
    def registry(self) -> AnalyzerRegistry:
        return self._registry

    def analyze(
        self,
        submission: Submission,
        context: AnalysisContext,
        analyzer_ids: Sequence[str] | None = None,
    ) -> tuple[AnalysisReport, ...]:
        selected = (
            tuple(analyzer_ids)
            if analyzer_ids is not None
            else self._registry.ids()
        )
        reports: list[AnalysisReport] = []

        for analyzer_id in selected:
            analyzer = self._registry.create(analyzer_id)
            try:
                report = analyzer.analyze(submission, context)
            except AnalyzerError:
                raise
            except Exception as exc:
                raise AnalyzerExecutionError(
                    f"analyzer {analyzer_id!r} failed: {exc}",
                    field="analyzer_id",
                ) from exc

            self._validate_report(analyzer_id, report)
            reports.append(report)

        return tuple(reports)

    def analyze_all(
        self, submission: Submission, context: AnalysisContext
    ) -> tuple[AnalysisReport, ...]:
        return self.analyze(submission, context, self._registry.ids())

    @staticmethod
    def _validate_report(analyzer_id: str, report: object) -> None:
        valid_report = ensure_report(report)
        if valid_report.analyzer_id != analyzer_id:
            raise AnalyzerContractError(
                (
                    f"analyzer {analyzer_id!r} returned report for "
                    f"{valid_report.analyzer_id!r}"
                ),
                field="analyzer_id",
            )
        if not valid_report.analyzer_version.strip():
            raise AnalyzerContractError(
                f"analyzer {analyzer_id!r} returned an empty analyzer_version",
                field="analyzer_version",
            )
