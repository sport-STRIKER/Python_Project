"""Сервис приёма: валидация и сохранение сдачи."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .hashing import compute_submission_hash
from .models import Submission
from .parser import SubmissionParser
from .repository import RepositoryResult, SubmissionRepository


@dataclass(frozen=True)
class IntakeResult:
    status: Literal["accepted", "duplicate"]
    submission: Submission
    content_hash: str


class SubmissionIntakeService:
    """Центральная точка приёма сдачи.

    Зависимости передаются через конструктор (Dependency Injection).
    Сервис не читает файлы, stdin или HTTP: это делает адаптер/CLI.
    """

    def __init__(
        self,
        repository: SubmissionRepository,
        parser: SubmissionParser | None = None,
    ) -> None:
        self._repository = repository
        self._parser = parser if parser is not None else SubmissionParser()

    def submit(self, payload: dict[str, Any]) -> IntakeResult:
        submission = self._parser.parse_mapping(payload)
        return self._store(submission)

    def submit_json(self, payload: str | bytes) -> IntakeResult:
        submission = self._parser.parse_json(payload)
        return self._store(submission)

    def _store(self, submission: Submission) -> IntakeResult:
        content_hash = compute_submission_hash(submission)
        stored: RepositoryResult = self._repository.add(submission, content_hash)
        return IntakeResult(
            status=stored.status,
            submission=stored.submission,
            content_hash=stored.content_hash,
        )
