"""Анализатор непустых строк текста и кода."""

from __future__ import annotations

from ..models import Submission
from .contracts import AnalysisContext, AnalysisReport, Evidence

ANALYZER_ID = "length"
ANALYZER_VERSION = "1.0.0"


def _non_empty_blocks(source: str, value: str) -> list[Evidence]:
    lines = value.splitlines()
    blocks: list[Evidence] = []
    start: int | None = None

    for index, line in enumerate(lines, start=1):
        if line.strip():
            if start is None:
                start = index
        elif start is not None:
            blocks.append(
                Evidence(
                    source=source,  # type: ignore[arg-type]
                    line_start=start,
                    line_end=index - 1,
                    snippet="\n".join(lines[start - 1 : index - 1]),
                )
            )
            start = None

    if start is not None:
        blocks.append(
            Evidence(
                source=source,  # type: ignore[arg-type]
                line_start=start,
                line_end=len(lines),
                snippet="\n".join(lines[start - 1 :]),
            )
        )
    return blocks


class LengthAnalyzer:
    """Считает непустые строки, не выставляет score."""

    analyzer_id = ANALYZER_ID
    analyzer_version = ANALYZER_VERSION

    def analyze(
        self, submission: Submission, context: AnalysisContext
    ) -> AnalysisReport:
        text = submission.content.text
        code = submission.content.code
        text_count = sum(1 for line in text.splitlines() if line.strip())
        code_count = sum(1 for line in code.splitlines() if line.strip())
        total = text_count + code_count

        evidence = tuple(
            _non_empty_blocks("text", text) + _non_empty_blocks("code", code)
        )

        return AnalysisReport(
            analyzer_id=self.analyzer_id,
            analyzer_version=self.analyzer_version,
            submission_id=submission.submission_id,
            assignment_id=submission.assignment_id,
            score=None,
            similarity=None,
            rubric_feedback=(
                "Non-empty lines counted: "
                f"text={text_count}, code={code_count}, total={total}. "
                "This analyzer does not assign a score (score=null)."
            ),
            evidence=evidence,
            metadata={
                "text_non_empty_lines": text_count,
                "code_non_empty_lines": code_count,
                "total_non_empty_lines": total,
            },
        )
