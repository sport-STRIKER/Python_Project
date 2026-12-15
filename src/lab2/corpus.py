"""Учебный корпус ЛР2: пары сходства и потоковое чтение JSONL."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    ValidationError,
)


class CorpusError(ValueError):
    """Ошибка структуры или содержимого корпуса."""

    def __init__(self, message: str, *, line: int | None = None) -> None:
        super().__init__(message)
        self.line = line


def split_for_family(family_id: str) -> str:
    """Возвращает split по префиксу family_id (``train-`` или ``test-``).

    Префикс делает разбиение явным и проверяемым: производные одной работы
    всегда получают одно и то же семейство, а семейство не может оказаться
    по обе стороны разбиения.
    """

    prefix, separator, remainder = family_id.partition("-")
    if not separator or not remainder or prefix not in {"train", "test"}:
        raise ValueError(
            "family_id must start with 'train-' or 'test-' followed by an id"
        )
    return prefix


class PairRecord(BaseModel):
    """Одна размеченная пара учебного корпуса.

    ``derivation_relation`` и ``template_only`` описывают происхождение
    примера, а не вердикт о плагиате.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pair_id: StrictStr = Field(min_length=1)
    submission_id_1: StrictStr = Field(min_length=1)
    submission_id_2: StrictStr = Field(min_length=1)
    student_id_1: StrictStr = Field(min_length=1)
    student_id_2: StrictStr = Field(min_length=1)
    assignment_id: StrictStr = Field(min_length=1)
    family_id: StrictStr = Field(min_length=1)
    derivation_relation: StrictBool
    template_only: StrictBool
    code_1: StrictStr
    code_2: StrictStr
    text_1: StrictStr
    text_2: StrictStr

    @property
    def split(self) -> str:
        return split_for_family(self.family_id)


@dataclass(frozen=True)
class SubmissionView:
    """Минимальное представление сдачи для сравнения."""

    submission_id: str
    student_id: str
    assignment_id: str
    family_id: str
    code: str
    text: str


def _submission_from_pair(pair: PairRecord, side: int) -> SubmissionView:
    if side == 1:
        return SubmissionView(
            submission_id=pair.submission_id_1,
            student_id=pair.student_id_1,
            assignment_id=pair.assignment_id,
            family_id=pair.family_id,
            code=pair.code_1,
            text=pair.text_1,
        )
    if side == 2:
        return SubmissionView(
            submission_id=pair.submission_id_2,
            student_id=pair.student_id_2,
            assignment_id=pair.assignment_id,
            family_id=pair.family_id,
            code=pair.code_2,
            text=pair.text_2,
        )
    raise ValueError("side must be 1 or 2")


def read_pairs(path: str | Path) -> Iterator[PairRecord]:
    """Лениво читает пары из JSONL.

    Функция является генератором: в памяти находится только текущая строка и
    множество уже встреченных ``pair_id`` для проверки уникальности.
    """

    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                pair = PairRecord.model_validate_json(line)
                split_for_family(pair.family_id)
            except (ValidationError, ValueError) as exc:
                raise CorpusError(
                    f"invalid pair at line {line_number}: {exc}",
                    line=line_number,
                ) from exc
            if pair.pair_id in seen:
                raise CorpusError(
                    f"duplicate pair_id at line {line_number}: {pair.pair_id!r}",
                    line=line_number,
                )
            seen.add(pair.pair_id)
            yield pair


def iter_submissions(pairs: Iterable[PairRecord]) -> Iterator[SubmissionView]:
    """Лениво выдаёт уникальные сдачи из пар.

    Хранится словарь уже выданных сдач, поэтому память растёт как O(N) по
    числу уникальных сдач. Это осознанный компромисс: без индекса невозможно
    проверить, что один ``submission_id`` не описан двумя разными текстами.
    """

    seen: dict[str, tuple[str, str, str, str]] = {}
    for pair in pairs:
        for side in (1, 2):
            submission = _submission_from_pair(pair, side)
            fingerprint = (
                submission.student_id,
                submission.assignment_id,
                submission.family_id,
                _sha256(submission.code + "\x00" + submission.text),
            )
            existing = seen.get(submission.submission_id)
            if existing is None:
                seen[submission.submission_id] = fingerprint
                yield submission
            elif existing != fingerprint:
                raise CorpusError(
                    "submission_id is reused with different content: "
                    f"{submission.submission_id!r}"
                )


def read_submissions(path: str | Path) -> Iterator[SubmissionView]:
    return iter_submissions(read_pairs(path))


def split_families(pairs: Iterable[PairRecord]) -> tuple[frozenset[str], frozenset[str]]:
    """Возвращает семейства Train и Test и проверяет их непересечение."""

    train: set[str] = set()
    test: set[str] = set()
    for pair in pairs:
        if pair.split == "train":
            train.add(pair.family_id)
        else:
            test.add(pair.family_id)
    overlap = train & test
    if overlap:
        raise CorpusError(
            "family_id appears in both splits: " + ", ".join(sorted(overlap))
        )
    return frozenset(train), frozenset(test)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def check_no_content_overlap(pairs: Iterable[PairRecord]) -> None:
    """Проверяет, что код и текст не встречаются в Train и Test одновременно.

    Разбиение по ``family_id`` защищает только от явного переиспользования
    семейства. Эта проверка ловит фактическую утечку: одинаковая сдача,
    попавшая в обе стороны под разными ``family_id``/``submission_id``.
    """

    train_code: dict[str, str] = {}
    test_code: dict[str, str] = {}
    train_text: dict[str, str] = {}
    test_text: dict[str, str] = {}

    for pair in pairs:
        if pair.split == "train":
            code_index, text_index = train_code, train_text
        else:
            code_index, text_index = test_code, test_text
        for submission_id, code, text in (
            (pair.submission_id_1, pair.code_1, pair.text_1),
            (pair.submission_id_2, pair.code_2, pair.text_2),
        ):
            code_index.setdefault(_sha256(code), submission_id)
            text_index.setdefault(_sha256(text), submission_id)

    code_overlap = set(train_code) & set(test_code)
    text_overlap = set(train_text) & set(test_text)
    if code_overlap or text_overlap:
        details: list[str] = []
        for digest in sorted(code_overlap):
            details.append(
                f"code {digest[:12]}: {train_code[digest]} <-> {test_code[digest]}"
            )
        for digest in sorted(text_overlap):
            details.append(
                f"text {digest[:12]}: {train_text[digest]} <-> {test_text[digest]}"
            )
        raise CorpusError(
            "content overlaps between train and test: " + "; ".join(details)
        )


def pair_to_dict(pair: PairRecord) -> dict[str, Any]:
    return pair.model_dump(mode="json")
