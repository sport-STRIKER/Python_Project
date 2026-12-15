from __future__ import annotations

from copy import deepcopy

import pytest

from lab1.exceptions import SubmissionFormatError, SubmissionSchemaError
from lab1.parser import SubmissionParser


def test_malformed_json_raises_format_error(parser: SubmissionParser):
    with pytest.raises(SubmissionFormatError) as exc_info:
        parser.parse_json('{"submission_id": "broken"')

    error = exc_info.value
    assert error.code == "submission_format_error"
    assert error.field == "$"
    assert "invalid json" in error.message.lower()
    assert set(error.to_dict()) == {"code", "field", "message"}


def test_top_level_array_is_schema_error(parser: SubmissionParser):
    with pytest.raises(SubmissionSchemaError) as exc_info:
        parser.parse_json("[]")

    assert exc_info.value.code == "submission_schema_error"
    assert exc_info.value.field == "$"


def test_missing_required_field(parser: SubmissionParser, valid_payload):
    del valid_payload["student_id"]

    with pytest.raises(SubmissionSchemaError) as exc_info:
        parser.parse_mapping(valid_payload)

    assert exc_info.value.field == "student_id"


def test_parser_does_not_mutate_nested_input(parser: SubmissionParser, valid_payload):
    before = deepcopy(valid_payload)

    parser.parse_mapping(valid_payload)

    assert valid_payload == before


def test_parse_json_valid(parser: SubmissionParser, valid_payload):
    import json

    submission = parser.parse_json(json.dumps(valid_payload))

    assert submission.submission_id == valid_payload["submission_id"]


def test_error_contract_has_code_field_message():
    error = SubmissionFormatError("bad json", field="$", line=7)
    payload = error.to_dict()

    assert payload == {
        "code": "submission_format_error",
        "field": "$",
        "message": "bad json",
        "line": 7,
    }
