"""Локальный анализатор требований задания (без вызова модели)."""

from __future__ import annotations

from ..models import Submission
from .contracts import AnalysisContext, AnalysisReport

ANALYZER_ID = "requirements-local"
ANALYZER_VERSION = "1.0.0"


class RequirementsAnalyzer:
    """Проверяет минимальное число строк и упомянутые разделы."""

    analyzer_id = ANALYZER_ID
    analyzer_version = ANALYZER_VERSION

    def analyze(
        self, submission: Submission, context: AnalysisContext
    ) -> AnalysisReport:
        text = submission.content.text
        code = submission.content.code
        total_non_empty = sum(
            1 for line in (text + "\n" + code).splitlines() if line.strip()
        )
        haystack = f"{text}\n{code}".lower()

        missing: list[str] = []
        for section in context.assignment.required_sections:
            if section == "ai_declaration":
                continue
            if section.lower() not in haystack:
                missing.append(section)

        lines_ok = total_non_empty >= context.assignment.min_non_empty_lines
        score = 1.0 if lines_ok and not missing else 0.0

        parts = [
            f"non-empty lines={total_non_empty}",
            f"minimum={context.assignment.min_non_empty_lines}",
            f"lines_ok={lines_ok}",
        ]
        if missing:
            parts.append("missing sections=" + ",".join(missing))
        else:
            parts.append("missing sections=none")

        return AnalysisReport(
            analyzer_id=self.analyzer_id,
            analyzer_version=self.analyzer_version,
            submission_id=submission.submission_id,
            assignment_id=submission.assignment_id,
            score=score,
            similarity=None,
            rubric_feedback="Local requirements check: " + "; ".join(parts) + ".",
            evidence=(),
            metadata={
                "total_non_empty_lines": total_non_empty,
                "missing_sections": missing,
                "lines_ok": lines_ok,
            },
        )
