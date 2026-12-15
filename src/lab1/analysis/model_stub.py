"""Stub модели с тем же контрактом результата, что и локальный анализатор."""

from __future__ import annotations

from ..config import BaselineModel, PipelineConfig
from ..feedback import FeedbackBuilder, InputPreparer
from ..models import Submission
from .contracts import AnalysisContext, AnalysisReport

ANALYZER_ID = "model-stub"
ANALYZER_VERSION = "1.0.0"


class ModelStubAnalyzer:
    """Детерминированная заглушка ML/LLM-модели.

    Подготовка входа и формирование feedback вынесены за интерфейсы
    ``InputPreparer`` и ``FeedbackBuilder`` и передаются через конструктор.
    """

    analyzer_id = ANALYZER_ID
    analyzer_version = ANALYZER_VERSION

    def __init__(
        self,
        config: PipelineConfig,
        preparer: InputPreparer,
        feedback: FeedbackBuilder,
    ) -> None:
        self._config = config
        self._preparer = preparer
        self._feedback = feedback
        self._model = BaselineModel(config)

    def analyze(
        self, submission: Submission, context: AnalysisContext
    ) -> AnalysisReport:
        model_input = self._preparer.prepare(submission, context)
        result = self._model.predict(model_input)
        feedback_text = self._feedback.build(result)

        return AnalysisReport(
            analyzer_id=self.analyzer_id,
            analyzer_version=self.analyzer_version,
            submission_id=submission.submission_id,
            assignment_id=submission.assignment_id,
            score=result.score,
            similarity=None,
            rubric_feedback=feedback_text,
            evidence=(),
            metadata={
                "config_hash": result.config_hash,
                "mode": result.mode.value,
                "prompt_template_version": model_input.prompt_template_version,
                "feature_schema_version": model_input.feature_schema_version,
                "feature_names": sorted(model_input.features),
            },
        )
