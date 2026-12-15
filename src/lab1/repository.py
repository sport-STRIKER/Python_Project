"""In-memory репозиторий сдач и обработка дубликатов/конфликтов."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from .exceptions import SubmissionConflictError
from .models import Submission


@dataclass(frozen=True)
class RepositoryResult:
    status: Literal["accepted", "duplicate"]
    submission: Submission
    content_hash: str


@dataclass(frozen=True)
class StoredSubmission:
    submission: Submission
    content_hash: str
    sequence: int


class SubmissionRepository(Protocol):
    """Порт репозитория. Сервис приёма зависит от протокола, не от класса."""

    def add(self, submission: Submission, content_hash: str) -> RepositoryResult: ...

    def get(self, submission_id: str) -> Submission | None: ...

    def __len__(self) -> int: ...


class InMemorySubmissionRepository:
    """Репозиторий в памяти.

    Состояние принадлежит экземпляру. Модульного глобального контейнера нет.
    """

    def __init__(self) -> None:
        self._items: dict[str, StoredSubmission] = {}
        self._sequence = 0

    def add(self, submission: Submission, content_hash: str) -> RepositoryResult:
        existing = self._items.get(submission.submission_id)
        if existing is None:
            self._sequence += 1
            self._items[submission.submission_id] = StoredSubmission(
                submission=submission,
                content_hash=content_hash,
                sequence=self._sequence,
            )
            return RepositoryResult(
                status="accepted",
                submission=submission,
                content_hash=content_hash,
            )

        if existing.content_hash == content_hash:
            return RepositoryResult(
                status="duplicate",
                submission=existing.submission,
                content_hash=existing.content_hash,
            )

        raise SubmissionConflictError(
            (
                f"submission_id {submission.submission_id!r} already exists "
                "with different content"
            ),
            field="submission_id",
        )

    def get(self, submission_id: str) -> Submission | None:
        stored = self._items.get(submission_id)
        return stored.submission if stored is not None else None

    def stored(self, submission_id: str) -> StoredSubmission | None:
        return self._items.get(submission_id)

    def all(self) -> tuple[StoredSubmission, ...]:
        return tuple(self._items.values())

    def __len__(self) -> int:
        return len(self._items)
