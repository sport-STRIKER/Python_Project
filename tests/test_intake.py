from __future__ import annotations

from copy import deepcopy

import pytest

from lab1.exceptions import SubmissionConflictError
from lab1.intake import SubmissionIntakeService
from lab1.repository import InMemorySubmissionRepository


def test_accept_submission(service: SubmissionIntakeService, repository, valid_payload):
    result = service.submit(valid_payload)

    assert result.status == "accepted"
    assert result.submission.submission_id == "sub-test-001"
    assert len(result.content_hash) == 64
    assert len(repository) == 1


def test_duplicate_same_id_and_hash_returns_existing(
    service: SubmissionIntakeService, repository, valid_payload
):
    first = service.submit(valid_payload)
    second = service.submit(deepcopy(valid_payload))

    assert first.status == "accepted"
    assert second.status == "duplicate"
    assert second.content_hash == first.content_hash
    assert second.submission == first.submission
    assert len(repository) == 1


def test_duplicate_with_reordered_keys_and_formatting(
    service: SubmissionIntakeService, repository, valid_payload
):
    first = service.submit(valid_payload)
    reordered = dict(reversed(list(deepcopy(valid_payload).items())))

    second = service.submit(reordered)

    assert second.status == "duplicate"
    assert second.content_hash == first.content_hash
    assert len(repository) == 1


def test_conflict_same_id_different_content_is_not_overwritten(
    service: SubmissionIntakeService, repository, valid_payload
):
    first = service.submit(valid_payload)
    changed = deepcopy(valid_payload)
    changed["content"]["text"] = "Different content."

    with pytest.raises(SubmissionConflictError) as exc_info:
        service.submit(changed)

    assert exc_info.value.code == "submission_conflict"
    assert exc_info.value.field == "submission_id"
    assert len(repository) == 1
    assert repository.get("sub-test-001") == first.submission
    assert repository.get("sub-test-001").content.text == "Line one.\n\nLine three."


def test_different_ids_same_content_are_both_accepted(
    service: SubmissionIntakeService, repository, valid_payload
):
    first = service.submit(valid_payload)
    other = deepcopy(valid_payload)
    other["submission_id"] = "sub-test-002"

    second = service.submit(other)

    assert first.status == "accepted"
    assert second.status == "accepted"
    assert len(repository) == 2


def test_repositories_are_isolated(valid_payload):
    first_repository = InMemorySubmissionRepository()
    second_repository = InMemorySubmissionRepository()
    first_service = SubmissionIntakeService(first_repository)
    second_service = SubmissionIntakeService(second_repository)

    first_service.submit(valid_payload)

    assert len(first_repository) == 1
    assert len(second_repository) == 0
    assert second_repository.get("sub-test-001") is None


def test_submit_does_not_mutate_input(service: SubmissionIntakeService, valid_payload):
    before = deepcopy(valid_payload)

    service.submit(valid_payload)

    assert valid_payload == before


def test_submit_json(service: SubmissionIntakeService, valid_payload):
    import json

    result = service.submit_json(json.dumps(valid_payload))

    assert result.status == "accepted"


def test_repository_exposes_stored_and_all(
    service: SubmissionIntakeService, repository, valid_payload
):
    result = service.submit(valid_payload)

    stored = repository.stored(result.submission.submission_id)
    assert stored is not None
    assert stored.submission == result.submission
    assert stored.content_hash == result.content_hash
    assert stored.sequence == 1
    assert repository.all() == (stored,)
    assert repository.stored("missing") is None
