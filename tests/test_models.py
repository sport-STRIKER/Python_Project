from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from lab1.exceptions import SubmissionSchemaError
from lab1.models import Submission
from lab1.parser import SubmissionParser


def test_valid_submission_is_parsed(parser: SubmissionParser, valid_payload):
    submission = parser.parse_mapping(valid_payload)

    assert submission.submission_id == "sub-test-001"
    assert submission.assignment_id == "lab1-python-core"
    assert submission.student_id == "student-test"
    assert submission.submitted_at.tzinfo is not None
    assert submission.content.text == "Line one.\n\nLine three."
    assert submission.ai_declaration.used is True
    assert submission.ai_declaration.tools == ("ChatGPT",)


def test_submission_is_frozen(submission: Submission):
    with pytest.raises(ValidationError):
        submission.student_id = "changed"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        submission.ai_declaration.used = False  # type: ignore[misc]


def test_naive_datetime_is_rejected(parser: SubmissionParser, valid_payload):
    valid_payload["submitted_at"] = "2026-02-10T12:00:00"

    with pytest.raises(SubmissionSchemaError) as exc_info:
        parser.parse_mapping(valid_payload)

    assert exc_info.value.code == "submission_schema_error"
    assert exc_info.value.field == "submitted_at"
    assert "timezone" in exc_info.value.message.lower()


def test_blank_student_id_is_rejected(parser: SubmissionParser, valid_payload):
    valid_payload["student_id"] = "   "

    with pytest.raises(SubmissionSchemaError) as exc_info:
        parser.parse_mapping(valid_payload)

    assert exc_info.value.field == "student_id"
    assert "blank" in exc_info.value.message.lower()


def test_unknown_top_level_field_is_rejected(parser: SubmissionParser, valid_payload):
    valid_payload["unexpected"] = "value"

    with pytest.raises(SubmissionSchemaError) as exc_info:
        parser.parse_mapping(valid_payload)

    assert exc_info.value.field == "unexpected"
    assert "extra" in exc_info.value.message.lower()


def test_unknown_nested_field_is_rejected(parser: SubmissionParser, valid_payload):
    valid_payload["ai_declaration"]["unexpected"] = True

    with pytest.raises(SubmissionSchemaError) as exc_info:
        parser.parse_mapping(valid_payload)

    assert exc_info.value.field == "ai_declaration.unexpected"


def test_ai_declaration_wrong_type_is_rejected(parser: SubmissionParser, valid_payload):
    valid_payload["ai_declaration"]["used"] = "yes"

    with pytest.raises(SubmissionSchemaError) as exc_info:
        parser.parse_mapping(valid_payload)

    assert exc_info.value.field == "ai_declaration.used"
    assert exc_info.value.code == "submission_schema_error"


def test_blank_tool_name_is_rejected(parser: SubmissionParser, valid_payload):
    valid_payload["ai_declaration"]["tools"] = [""]

    with pytest.raises(SubmissionSchemaError) as exc_info:
        parser.parse_mapping(valid_payload)

    assert exc_info.value.field == "ai_declaration.tools"


def test_content_wrong_type_is_rejected(parser: SubmissionParser, valid_payload):
    valid_payload["content"]["text"] = 123

    with pytest.raises(SubmissionSchemaError) as exc_info:
        parser.parse_mapping(valid_payload)

    assert exc_info.value.field == "content.text"


def test_input_mapping_is_not_mutated(parser: SubmissionParser, valid_payload):
    before = deepcopy(valid_payload)

    parser.parse_mapping(valid_payload)

    assert valid_payload == before


def test_json_dump_preserves_timezone(submission: Submission):
    dumped = submission.model_dump(mode="json")

    assert dumped["submitted_at"] == "2026-02-10T12:00:00+03:00"
    assert dumped["ai_declaration"]["tools"] == ["ChatGPT"]
