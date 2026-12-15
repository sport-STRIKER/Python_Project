"""Задания (assignments) и их каталог."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from .exceptions import AssignmentNotFoundError


class Assignment(BaseModel):
    """Требования задания, передаваемые анализаторам через контекст."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    assignment_id: StrictStr = Field(min_length=1)
    title: StrictStr = Field(min_length=1)
    allowed_templates: tuple[StrictStr, ...] = ()
    required_sections: tuple[StrictStr, ...] = ()
    min_non_empty_lines: int = Field(default=0, ge=0)
    max_score: float = Field(default=100.0, gt=0)

    @field_validator("assignment_id", "title")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be blank")
        return value

    @field_validator("allowed_templates")
    @classmethod
    def _templates_are_single_lines(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for template in value:
            if "\n" in template or "\r" in template:
                raise ValueError("allowed template must be a single line")
        return value


class AssignmentsDocument(BaseModel):
    """Корневой документ ``assignments.json``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    assignments: tuple[Assignment, ...]

    @field_validator("assignments")
    @classmethod
    def _ids_are_unique(cls, value: tuple[Assignment, ...]) -> tuple[Assignment, ...]:
        ids = [item.assignment_id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("assignment_id values must be unique")
        return value


class AssignmentCatalog:
    """Неизменяемый каталог заданий, построенный по ``assignment_id``."""

    def __init__(self, assignments: Iterable[Assignment]) -> None:
        by_id: dict[str, Assignment] = {}
        for assignment in assignments:
            if assignment.assignment_id in by_id:
                raise ValueError(
                    f"duplicate assignment_id: {assignment.assignment_id!r}"
                )
            by_id[assignment.assignment_id] = assignment
        self._by_id: Mapping[str, Assignment] = MappingProxyType(by_id)

    @classmethod
    def from_file(cls, path: str | Path) -> "AssignmentCatalog":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        document = AssignmentsDocument.model_validate(payload)
        return cls(document.assignments)

    def get(self, assignment_id: str) -> Assignment:
        try:
            return self._by_id[assignment_id]
        except KeyError as exc:
            raise AssignmentNotFoundError(
                f"unknown assignment_id: {assignment_id!r}",
                field="assignment_id",
            ) from exc

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_id))

    def __len__(self) -> int:
        return len(self._by_id)
