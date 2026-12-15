"""Корпус: исходные данные отделены от будущих признаков и меток."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType

from .models import AIDeclaration, Submission


@dataclass(frozen=True)
class CorpusRecord:
    """Запись корпуса.

    ``text`` и ``code`` — исходные данные. ``features`` — место для будущих
    признаков; на этапе А оно пустое. ``ai_declaration`` хранится только для
    аудита и никогда не используется как ``label``.
    """

    submission_id: str
    assignment_id: str
    student_id: str
    submitted_at: datetime
    text: str
    code: str
    features: Mapping[str, float] = field(default_factory=dict)
    ai_declaration: AIDeclaration | None = None
    label: str | None = None
    processing_version: str = "lab1-v1"

    def __post_init__(self) -> None:
        if self.label is not None:
            raise ValueError(
                "ai_declaration must not be used as a training label"
            )
        object.__setattr__(
            self,
            "features",
            MappingProxyType(dict(self.features)),
        )

    @classmethod
    def from_submission(
        cls, submission: Submission, *, processing_version: str = "lab1-v1"
    ) -> "CorpusRecord":
        return cls(
            submission_id=submission.submission_id,
            assignment_id=submission.assignment_id,
            student_id=submission.student_id,
            submitted_at=submission.submitted_at,
            text=submission.content.text,
            code=submission.content.code,
            features={},
            ai_declaration=submission.ai_declaration,
            label=None,
            processing_version=processing_version,
        )


class CorpusBuilder:
    """Строит записи корпуса из принятых сдач."""

    def __init__(self, processing_version: str = "lab1-v1") -> None:
        self._processing_version = processing_version

    @property
    def processing_version(self) -> str:
        return self._processing_version

    def build(self, submission: Submission) -> CorpusRecord:
        return CorpusRecord.from_submission(
            submission, processing_version=self._processing_version
        )
