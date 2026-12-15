from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from lab1.assignments import Assignment
from lab1.parser import SubmissionParser
from lab1.repository import InMemorySubmissionRepository
from lab1.intake import SubmissionIntakeService

BASE_PAYLOAD: dict[str, Any] = {
    "submission_id": "sub-test-001",
    "assignment_id": "lab1-python-core",
    "student_id": "student-test",
    "submitted_at": "2026-02-10T12:00:00+03:00",
    "content": {
        "text": "Line one.\n\nLine three.",
        "code": "def solve(data):\n    result = []\n    return result",
    },
    "ai_declaration": {
        "used": True,
        "tools": ["ChatGPT"],
        "details": "Used for Pydantic explanation.",
    },
}


@pytest.fixture
def valid_payload() -> dict[str, Any]:
    return deepcopy(BASE_PAYLOAD)


@pytest.fixture
def parser() -> SubmissionParser:
    return SubmissionParser()


@pytest.fixture
def submission(parser: SubmissionParser, valid_payload: dict[str, Any]):
    return parser.parse_mapping(valid_payload)


@pytest.fixture
def assignment() -> Assignment:
    return Assignment(
        assignment_id="lab1-python-core",
        title="Lab 1 Python Core",
        allowed_templates=("def solve(data):", "    return result"),
        required_sections=("ai_declaration",),
        min_non_empty_lines=3,
    )


@pytest.fixture
def repository() -> InMemorySubmissionRepository:
    return InMemorySubmissionRepository()


@pytest.fixture
def service(repository: InMemorySubmissionRepository) -> SubmissionIntakeService:
    return SubmissionIntakeService(repository)


@pytest.fixture
def write_jsonl(tmp_path: Path):
    def _write(records: list[Any], name: str = "input.jsonl") -> Path:
        path = tmp_path / name
        lines: list[str] = []
        for record in records:
            if isinstance(record, str):
                lines.append(record)
            else:
                lines.append(json.dumps(record, ensure_ascii=False))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    return _write
