"""Третий анализатор: полнота AI-декларации.

Добавляется регистрацией в реестре; центральный сервис не изменяется.
"""

from __future__ import annotations

from ..models import Submission
from .contracts import AnalysisContext, AnalysisReport

ANALYZER_ID = "ai-declaration"
ANALYZER_VERSION = "1.0.0"


class AIDeclarationAnalyzer:
    """Проверяет непустую AI-декларацию при ``used=true``."""

    analyzer_id = ANALYZER_ID
    analyzer_version = ANALYZER_VERSION

    def analyze(
        self, submission: Submission, context: AnalysisContext
    ) -> AnalysisReport:
        declaration = submission.ai_declaration
        tools = tuple(item for item in declaration.tools if item.strip())
        details = declaration.details.strip()

        if not declaration.used:
            complete = True
            feedback = (
                "AI declaration: used=false. A non-empty declaration is not "
                "required."
            )
        elif tools or details:
            complete = True
            feedback = (
                "AI declaration: used=true and the declaration is non-empty "
                f"(tools={len(tools)}, details_present={bool(details)})."
            )
        else:
            complete = False
            feedback = (
                "AI declaration: used=true, but tools and details are empty. "
                "A non-empty declaration is required."
            )

        return AnalysisReport(
            analyzer_id=self.analyzer_id,
            analyzer_version=self.analyzer_version,
            submission_id=submission.submission_id,
            assignment_id=submission.assignment_id,
            score=None,
            similarity=None,
            rubric_feedback=feedback,
            evidence=(),
            metadata={
                "used": declaration.used,
                "complete": complete,
                "tools": list(tools),
                "details_present": bool(details),
            },
        )
