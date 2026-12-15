from __future__ import annotations

import json
from pathlib import Path

import pytest

from lab1.exceptions import SubmissionFormatError
from lab1.models import Submission
from lab1.parser import SubmissionParser
from lab1.sources import InMemorySubmissionSource, JSONLSubmissionSource


def _two_submissions(parser: SubmissionParser, valid_payload) -> list[Submission]:
    first = parser.parse_mapping(valid_payload)
    second_payload = dict(valid_payload)
    second_payload["submission_id"] = "sub-test-002"
    second_payload["student_id"] = "student-2"
    second = parser.parse_mapping(second_payload)
    return [first, second]


@pytest.mark.parametrize("kind", ["jsonl", "memory"])
def test_submission_source_contract(
    kind, tmp_path: Path, parser: SubmissionParser, valid_payload, write_jsonl
):
    submissions = _two_submissions(parser, valid_payload)

    if kind == "jsonl":
        path = write_jsonl([valid_payload, {**valid_payload, "submission_id": "sub-test-002", "student_id": "student-2"}])
        source = JSONLSubmissionSource(path)
    else:
        source = InMemorySubmissionSource(submissions)

    with source as opened:
        assert opened.closed is False
        assert list(opened) == submissions

    assert opened.closed is True


def test_jsonl_source_closes_on_error(
    parser: SubmissionParser, valid_payload, write_jsonl
):
    path = write_jsonl([valid_payload, "{broken"])
    source = JSONLSubmissionSource(path)

    with pytest.raises(SubmissionFormatError) as exc_info:
        with source:
            list(source)

    assert source.closed is True
    assert exc_info.value.line == 2


def test_jsonl_source_closes_on_early_break(
    parser: SubmissionParser, valid_payload, write_jsonl
):
    path = write_jsonl([valid_payload])
    source = JSONLSubmissionSource(path)

    with source:
        for _ in source:
            break

    assert source.closed is True


def test_jsonl_source_requires_context_manager(valid_payload, write_jsonl):
    path = write_jsonl([valid_payload])
    source = JSONLSubmissionSource(path)

    with pytest.raises(RuntimeError):
        list(source)


def test_jsonl_source_rejects_iteration_before_enter(valid_payload, write_jsonl):
    path = write_jsonl([valid_payload])
    source = JSONLSubmissionSource(path)

    with pytest.raises(RuntimeError):
        iter(source)


def test_in_memory_source_requires_context_manager(
    parser: SubmissionParser, valid_payload
):
    source = InMemorySubmissionSource([parser.parse_mapping(valid_payload)])

    with pytest.raises(RuntimeError):
        list(source)


def test_jsonl_source_missing_file(tmp_path: Path):
    source = JSONLSubmissionSource(tmp_path / "missing.jsonl")

    with pytest.raises(FileNotFoundError):
        with source:
            list(source)

    assert source.closed is True


def test_jsonl_source_exit_without_enter_is_safe(tmp_path: Path):
    source = JSONLSubmissionSource(tmp_path / "never-opened.jsonl")

    source.__exit__(None, None, None)

    assert source.closed is True


def test_jsonl_source_skips_blank_lines(parser, valid_payload, write_jsonl):
    path = write_jsonl(["", "   ", valid_payload, ""])
    source = JSONLSubmissionSource(path)

    with source as opened:
        items = list(opened)

    assert items == [parser.parse_mapping(valid_payload)]
    assert source.closed is True


def test_jsonl_source_reports_invalid_utf8_line_and_closes(
    parser: SubmissionParser, valid_payload, tmp_path: Path
):
    path = tmp_path / "bad_bytes.jsonl"
    good = json.dumps(valid_payload, ensure_ascii=False).encode("utf-8")
    path.write_bytes(good + b"\n" + b"\xff\xfe{broken\n")
    source = JSONLSubmissionSource(path, parser)

    with pytest.raises(SubmissionFormatError) as exc_info:
        with source:
            list(source)

    assert source.closed is True
    assert exc_info.value.line == 2
    assert exc_info.value.field == "$"
