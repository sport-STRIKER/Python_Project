"""Источники сдач: JSONL-файл и in-memory коллекция.

Оба источника реализуют структурный протокол ``SubmissionSource`` и
управляют ресурсом через ``__enter__``/``__exit__``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Protocol, Self

from .exceptions import SubmissionError, SubmissionFormatError
from .models import Submission
from .parser import SubmissionParser


class SubmissionSource(Protocol):
    """Контракт источника сдач."""

    def __enter__(self) -> Self: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...

    def __iter__(self) -> Iterator[Submission]: ...


class JSONLSubmissionSource:
    """Построчный источник JSONL.

    Файл открывается в ``__enter__`` и закрывается в ``__exit__`` даже при
    исключении или досрочном прекращении итерации.
    """

    def __init__(
        self, path: str | Path, parser: SubmissionParser | None = None
    ) -> None:
        self._path = Path(path)
        self._parser = parser if parser is not None else SubmissionParser()
        self._handle: object | None = None
        self._closed = True

    def __enter__(self) -> "JSONLSubmissionSource":
        self._handle = self._path.open("rb")
        self._closed = False
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        handle = self._handle
        if handle is not None:
            handle.close()  # type: ignore[attr-defined]
        self._handle = None
        self._closed = True

    def __iter__(self) -> Iterator[Submission]:
        if self._handle is None:
            raise RuntimeError(
                "JSONLSubmissionSource must be used as a context manager"
            )
        return self._iter_lines(self._handle)

    def _iter_lines(self, handle: object) -> Iterator[Submission]:
        for line_number, raw_line in enumerate(handle, start=1):  # type: ignore[arg-type]
            if not raw_line.strip():
                continue
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise SubmissionFormatError(
                    f"invalid UTF-8: {exc}", field="$", line=line_number
                ) from exc
            try:
                yield self._parser.parse_json(line)
            except SubmissionError as exc:
                exc.line = line_number
                raise

    @property
    def closed(self) -> bool:
        return self._closed


class InMemorySubmissionSource:
    """Источник поверх неизменяемого кортежа сдач."""

    def __init__(self, submissions: Iterable[Submission]) -> None:
        self._submissions = tuple(submissions)
        self._entered = False
        self._closed = False

    def __enter__(self) -> "InMemorySubmissionSource":
        self._entered = True
        self._closed = False
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._entered = False
        self._closed = True

    def __iter__(self) -> Iterator[Submission]:
        if not self._entered:
            raise RuntimeError(
                "InMemorySubmissionSource must be used as a context manager"
            )
        return iter(self._submissions)

    @property
    def closed(self) -> bool:
        return self._closed
