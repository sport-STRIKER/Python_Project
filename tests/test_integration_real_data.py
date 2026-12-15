"""Интеграционные проверки на реальных файлах из data/.

Эти тесты дополняют unit-тесты и проверяют сценарии из PDF целиком:
импорт корпуса -> manifest -> CorpusRecord -> анализаторы -> отчёты.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from lab1.analysis import AnalysisContext, AnalysisService, build_default_registry
from lab1.assignments import AssignmentCatalog
from lab1.config import AnalysisMode, BaselineModel, PipelineConfig
from lab1.corpus import CorpusBuilder, CorpusRecord
from lab1.feedback import BaselineFeedbackBuilder, LocalInputPreparer
from lab1.importing import JsonlImporter
from lab1.intake import SubmissionIntakeService
from lab1.manifest import build_manifest
from lab1.repository import InMemorySubmissionRepository

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

EXPECTED_ANALYZERS = {
    "ai-declaration",
    "length",
    "model-stub",
    "requirements-local",
    "template",
}


def _import(path: Path, *, version: str = "lab1-v1"):
    repository = InMemorySubmissionRepository()
    importer = JsonlImporter(
        SubmissionIntakeService(repository), processing_version=version
    )
    return repository, importer.import_file(path)


def _ml_config() -> PipelineConfig:
    return PipelineConfig(
        mode=AnalysisMode.ML, feature_schema_version="features-v1"
    )


def _assert_evidence_inside_content(report, submission) -> None:
    for item in report.evidence:
        content = (
            submission.content.text
            if item.source == "text"
            else submission.content.code
        )
        lines = content.splitlines()
        assert 1 <= item.line_start <= item.line_end <= len(lines)
        assert item.snippet == "\n".join(
            lines[item.line_start - 1 : item.line_end]
        )


def test_real_valid_corpus_end_to_end():
    repository, report = _import(DATA / "submissions.jsonl", version="real-v1")

    assert len(repository) == 3
    assert len(report.accepted) == 3
    assert report.duplicate == ()
    assert report.errors == ()
    assert [record.line_number for record in report.accepted] == [1, 2, 3]

    manifest = build_manifest(
        report,
        source_file=str(DATA / "submissions.jsonl"),
        processing_version="real-v1",
        manifest_version="1.0",
    )
    assert len(manifest.entries) == 3
    assert all(
        re.fullmatch(r"[0-9a-f]{64}", entry.content_hash)
        for entry in manifest.entries
    )
    assert {
        entry.content_hash for entry in manifest.entries
    } == {
        record.content_hash for record in report.accepted
    }
    assert all(entry.processing_version == "real-v1" for entry in manifest.entries)

    catalog = AssignmentCatalog.from_file(DATA / "assignments.json")
    config = _ml_config()
    service = AnalysisService(build_default_registry(config))
    builder = CorpusBuilder(processing_version="real-v1")

    for record in report.accepted:
        submission = record.submission
        assignment = catalog.get(submission.assignment_id)
        context = AnalysisContext(assignment=assignment, source_name="jsonl")
        before = submission.model_dump(mode="json")

        reports = service.analyze_all(submission, context)

        assert {item.analyzer_id for item in reports} == EXPECTED_ANALYZERS
        assert submission.model_dump(mode="json") == before
        for analyzer_report in reports:
            assert analyzer_report.analyzer_version
            assert analyzer_report.rubric_feedback
            assert 0.0 <= (analyzer_report.similarity or 0.0) <= 1.0
            _assert_evidence_inside_content(analyzer_report, submission)

        corpus_record = builder.build(submission)
        assert corpus_record.label is None
        assert corpus_record.features == {}
        assert corpus_record.processing_version == "real-v1"
        assert corpus_record.text == submission.content.text
        assert corpus_record.code == submission.content.code


def test_real_invalid_corpus_reports_every_bad_line():
    _, report = _import(DATA / "invalid_submissions.jsonl")

    assert len(report.accepted) == 1
    assert len(report.duplicate) == 1
    assert len(report.errors) == 6
    assert report.accepted[0].line_number == 6
    assert report.duplicate[0].line_number == 7

    observed = [(error.line_number, error.code, error.field) for error in report.errors]
    assert observed == [
        (1, "submission_format_error", "$"),
        (2, "submission_schema_error", "submitted_at"),
        (3, "submission_schema_error", "student_id"),
        (4, "submission_schema_error", "unexpected"),
        (5, "submission_schema_error", "ai_declaration.used"),
        (8, "submission_conflict", "submission_id"),
    ]

    manifest = build_manifest(
        report,
        source_file=str(DATA / "invalid_submissions.jsonl"),
        processing_version="lab1-v1",
    )
    assert len(manifest.entries) == 1
    assert manifest.entries[0].submission_id == "sub-3001"
    assert manifest.entries[0].line_number == 6


def test_real_submission_flows_through_ml_and_llm_configs():
    _, report = _import(DATA / "submissions.jsonl")
    submission = next(
        record.submission
        for record in report.accepted
        if record.submission.submission_id == "sub-1003"
    )
    catalog = AssignmentCatalog.from_file(DATA / "assignments.json")
    context = AnalysisContext(
        assignment=catalog.get(submission.assignment_id),
        source_name="jsonl",
    )

    ml_config = _ml_config()
    llm_config = PipelineConfig(
        mode=AnalysisMode.LLM, prompt_template_version="prompt-v1"
    )

    assert ml_config.config_hash != llm_config.config_hash

    ml_input = LocalInputPreparer(ml_config).prepare(submission, context)
    llm_input = LocalInputPreparer(llm_config).prepare(submission, context)

    assert ml_input.text == submission.content.text
    assert ml_input.code == submission.content.code
    assert set(ml_input.features) == {
        "text_chars",
        "code_chars",
        "text_non_empty_lines",
        "code_non_empty_lines",
    }
    assert ml_input.prompt is None
    assert llm_input.features == {}
    assert llm_input.prompt is not None
    assert "local-llm" not in llm_input.prompt
    assert "Черновик README." not in llm_input.prompt

    for config in (ml_config, llm_config):
        registry = build_default_registry(config)
        service = AnalysisService(registry)
        first = service.analyze(submission, context, ["model-stub"])
        second = service.analyze(submission, context, ["model-stub"])

        assert first[0].metadata["config_hash"] == config.config_hash
        assert first[0].metadata["mode"] == config.mode.value
        assert first[0].model_dump(mode="json") == second[0].model_dump(mode="json")

        prepared = LocalInputPreparer(config).prepare(submission, context)
        text = BaselineFeedbackBuilder().build(
            BaselineModel(config).predict(prepared)
        )
        assert "Baseline mode=" in text


def test_real_corpus_record_rejects_ai_declaration_as_label():
    _, report = _import(DATA / "submissions.jsonl")
    submission = report.accepted[0].submission

    record = CorpusRecord.from_submission(submission)
    assert record.label is None

    with pytest.raises(ValueError, match="training label"):
        CorpusRecord(
            submission_id=submission.submission_id,
            assignment_id=submission.assignment_id,
            student_id=submission.student_id,
            submitted_at=submission.submitted_at,
            text=submission.content.text,
            code=submission.content.code,
            ai_declaration=submission.ai_declaration,
            label="from-ai-declaration",
        )
