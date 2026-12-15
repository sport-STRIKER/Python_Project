from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from lab1.assignments import Assignment, AssignmentCatalog, AssignmentsDocument
from lab1.config import AnalysisMode, BaselineModel, PipelineConfig
from lab1.corpus import CorpusBuilder, CorpusRecord
from lab1.exceptions import AssignmentNotFoundError
from lab1.importing import JsonlImporter
from lab1.intake import SubmissionIntakeService
from lab1.manifest import CorpusManifest, ManifestEntry, build_manifest
from lab1.repository import InMemorySubmissionRepository


def test_pipeline_config_requires_mode_specific_version():
    with pytest.raises(ValueError):
        PipelineConfig(mode=AnalysisMode.ML)

    with pytest.raises(ValueError):
        PipelineConfig(mode=AnalysisMode.LLM)


def test_pipeline_config_rejects_unknown_mode():
    with pytest.raises(ValueError):
        PipelineConfig(mode="unknown", feature_schema_version="features-v1")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("mode", "extra"),
    [
        (AnalysisMode.ML, {"prompt_template_version": "prompt-v1"}),
        (AnalysisMode.LLM, {"feature_schema_version": "features-v1"}),
    ],
)
def test_pipeline_config_rejects_version_of_other_mode(mode, extra):
    values = {
        "feature_schema_version": "features-v1",
        "prompt_template_version": "prompt-v1",
    }
    values.update(extra)

    with pytest.raises(ValueError, match="is not used in"):
        PipelineConfig(mode=mode, **values)


def test_config_hash_is_deterministic():
    first = PipelineConfig(
        mode=AnalysisMode.ML, feature_schema_version="features-v1"
    )
    second = PipelineConfig(
        mode=AnalysisMode.ML, feature_schema_version="features-v1"
    )
    changed = PipelineConfig(
        mode=AnalysisMode.ML, feature_schema_version="features-v2"
    )

    assert first.config_hash == second.config_hash
    assert first.config_hash != changed.config_hash
    assert len(first.config_hash) == 64


def test_config_hash_differs_between_modes():
    ml = PipelineConfig(mode=AnalysisMode.ML, feature_schema_version="features-v1")
    llm = PipelineConfig(mode=AnalysisMode.LLM, prompt_template_version="prompt-v1")

    assert ml.config_hash != llm.config_hash


def test_baseline_is_deterministic(submission):
    config = PipelineConfig(
        mode=AnalysisMode.ML, feature_schema_version="features-v1"
    )
    record = CorpusRecord.from_submission(submission)
    model = BaselineModel(config)

    first = model.predict(record)
    second = model.predict(record)

    assert first == second
    assert first.label == "baseline"
    assert first.score is None
    assert first.config_hash == config.config_hash


def test_corpus_separates_source_and_features(submission):
    record = CorpusRecord.from_submission(submission, processing_version="v-test")

    assert record.text == submission.content.text
    assert record.code == submission.content.code
    assert record.features == {}
    assert record.label is None
    assert record.ai_declaration == submission.ai_declaration
    assert record.processing_version == "v-test"


def test_corpus_features_are_read_only(submission):
    record = CorpusRecord.from_submission(submission)

    with pytest.raises(TypeError):
        record.features["new_feature"] = 1.0  # type: ignore[index]


def test_corpus_rejects_ai_declaration_as_label(submission):
    with pytest.raises(ValueError):
        CorpusRecord(
            submission_id="s",
            assignment_id="a",
            student_id="st",
            submitted_at=submission.submitted_at,
            text="t",
            code="c",
            label="ai_declaration",
        )


def test_assignment_catalog_loads_file():
    path = Path(__file__).resolve().parents[1] / "data" / "assignments.json"
    catalog = AssignmentCatalog.from_file(path)

    assert len(catalog) == 3
    assignment = catalog.get("lab1-python-core")
    assert assignment.allowed_templates == ("def solve(data):", "    return result")
    assert "lab1-ai-mlops" in catalog.ids()
    assert "lab2-similarity" in catalog.ids()


def test_assignment_catalog_unknown_id():
    catalog = AssignmentCatalog(
        [Assignment(assignment_id="a", title="A")]
    )

    with pytest.raises(AssignmentNotFoundError):
        catalog.get("missing")


def test_assignment_rejects_multiline_template():
    with pytest.raises(ValidationError):
        Assignment(
            assignment_id="a",
            title="A",
            allowed_templates=("line1\nline2",),
        )


def test_manifest_from_report(valid_payload, write_jsonl):
    path = write_jsonl([valid_payload, valid_payload, "{broken"])
    service = SubmissionIntakeService(InMemorySubmissionRepository())
    report = JsonlImporter(service).import_file(path)

    manifest = build_manifest(
        report,
        source_file=str(path),
        processing_version="lab1-v1",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    assert len(report.accepted) == 1
    assert len(report.duplicate) == 1
    assert len(report.errors) == 1
    assert len(manifest.entries) == 1
    entry = manifest.entries[0]
    assert entry.submission_id == valid_payload["submission_id"]
    assert entry.assignment_id == valid_payload["assignment_id"]
    assert len(entry.content_hash) == 64
    assert entry.line_number == 1
    assert entry.processing_version == "lab1-v1"
    assert manifest.created_at.tzinfo is not None


def test_manifest_roundtrip(valid_payload, write_jsonl):
    path = write_jsonl([valid_payload])
    service = SubmissionIntakeService(InMemorySubmissionRepository())
    report = JsonlImporter(service).import_file(path)
    manifest = build_manifest(
        report,
        source_file=str(path),
        processing_version="lab1-v1",
    )

    restored = CorpusManifest.model_validate_json(manifest.model_dump_json())

    assert restored == manifest


def test_manifest_rejects_bad_hash():
    with pytest.raises(ValidationError):
        ManifestEntry(
            submission_id="s",
            assignment_id="a",
            content_hash="not-a-sha256",
            source_file="f",
            line_number=1,
            processing_version="v",
        )


def test_import_report_to_dict(valid_payload, write_jsonl):
    path = write_jsonl([valid_payload, "{broken"])
    service = SubmissionIntakeService(InMemorySubmissionRepository())
    report = JsonlImporter(service).import_file(path)

    payload = report.to_dict()

    assert set(payload) == {"accepted", "duplicate", "errors"}
    assert payload["accepted"][0]["submission_id"] == valid_payload["submission_id"]
    assert payload["errors"][0]["line"] == 2
    assert report.total == 2


def test_pipeline_config_rejects_blank_baseline_version():
    with pytest.raises(ValueError, match="baseline_version"):
        PipelineConfig(
            mode=AnalysisMode.ML,
            feature_schema_version="features-v1",
            baseline_version="   ",
        )


def test_baseline_model_exposes_its_config(submission):
    config = PipelineConfig(
        mode=AnalysisMode.ML, feature_schema_version="features-v1"
    )
    model = BaselineModel(config)

    assert model.config is config
    assert model.predict(CorpusRecord.from_submission(submission)).config_hash == (
        config.config_hash
    )


def test_corpus_builder_delegates_processing_version(submission):
    builder = CorpusBuilder(processing_version="corpus-v2")
    record = builder.build(submission)

    assert builder.processing_version == "corpus-v2"
    assert record.processing_version == "corpus-v2"
    assert record.submission_id == submission.submission_id
    assert record.label is None


def test_assignment_rejects_blank_identifier_and_title():
    with pytest.raises(ValidationError):
        Assignment(assignment_id="   ", title="A")

    with pytest.raises(ValidationError):
        Assignment(assignment_id="a", title="   ")


def test_assignments_document_rejects_duplicate_ids():
    duplicate = Assignment(assignment_id="same", title="A")

    with pytest.raises(ValidationError):
        AssignmentsDocument(assignments=(duplicate, duplicate))


def test_assignment_catalog_rejects_duplicates():
    duplicate = Assignment(assignment_id="same", title="A")

    with pytest.raises(ValueError, match="duplicate assignment_id"):
        AssignmentCatalog([duplicate, duplicate])


def test_import_file_skips_blank_lines_and_exposes_version(tmp_path, valid_payload):
    path = tmp_path / "with-blanks.jsonl"
    path.write_text("\n\n" + json.dumps(valid_payload) + "\n\n", encoding="utf-8")
    service = SubmissionIntakeService(InMemorySubmissionRepository())
    importer = JsonlImporter(service, processing_version="import-v9")

    report = importer.import_file(path)

    assert importer.processing_version == "import-v9"
    assert len(report.accepted) == 1
    assert report.accepted[0].line_number == 3
    assert report.total == 1
