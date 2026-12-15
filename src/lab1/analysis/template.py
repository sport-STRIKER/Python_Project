"""Анализатор точных совпадений с разрешёнными шаблонами."""

from __future__ import annotations

from ..models import Submission
from .contracts import AnalysisContext, AnalysisReport, Evidence

ANALYZER_ID = "template"
ANALYZER_VERSION = "1.0.0"


class TemplateAnalyzer:
    """Ищет точные строки разрешённого шаблона в тексте и коде.

    Строка считается совпадением только при полном равенстве (без учёта
    завершающего перевода строки). Совпадения разрешены заданием и не
    трактуются как нарушение. ``evidence`` содержит номера строк исходного
    содержимого.
    """

    analyzer_id = ANALYZER_ID
    analyzer_version = ANALYZER_VERSION

    def analyze(
        self, submission: Submission, context: AnalysisContext
    ) -> AnalysisReport:
        templates = context.assignment.allowed_templates
        sources = (
            ("text", submission.content.text),
            ("code", submission.content.code),
        )

        evidence: list[Evidence] = []
        matched_templates: set[int] = set()

        for template_index, template in enumerate(templates):
            for source_name, content in sources:
                for line_number, line in enumerate(content.splitlines(), start=1):
                    if line == template:
                        matched_templates.add(template_index)
                        evidence.append(
                            Evidence(
                                source=source_name,  # type: ignore[arg-type]
                                line_start=line_number,
                                line_end=line_number,
                                snippet=line,
                            )
                        )

        template_count = len(templates)
        similarity = (
            len(matched_templates) / template_count if template_count else 0.0
        )

        if template_count == 0:
            feedback = (
                "No allowed templates are configured for this assignment; "
                "similarity=0.00."
            )
        elif matched_templates:
            feedback = (
                f"Exact allowed-template lines found: {len(matched_templates)} "
                f"of {template_count} (similarity={similarity:.2f}). "
                "These matches are allowed by the assignment and are not a "
                "violation."
            )
        else:
            feedback = (
                "No exact allowed-template lines found "
                f"(similarity={similarity:.2f} of {template_count} configured)."
            )

        return AnalysisReport(
            analyzer_id=self.analyzer_id,
            analyzer_version=self.analyzer_version,
            submission_id=submission.submission_id,
            assignment_id=submission.assignment_id,
            score=None,
            similarity=similarity,
            rubric_feedback=feedback,
            evidence=tuple(evidence),
            metadata={
                "template_count": template_count,
                "matched_template_indices": sorted(matched_templates),
            },
        )
