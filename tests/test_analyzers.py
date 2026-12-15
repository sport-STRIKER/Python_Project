from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from lab1.analysis import (
    AIDeclarationAnalyzer,
    AnalysisContext,
    AnalysisReport,
    AnalysisService,
    AnalyzerRegistry,
    Evidence,
    LengthAnalyzer,
    ModelStubAnalyzer,
    RequirementsAnalyzer,
    TemplateAnalyzer,
    build_default_registry,
)
from lab1.assignments import Assignment
from lab1.config import AnalysisMode, PipelineConfig
from lab1.exceptions import (
    AnalyzerContractError,
    AnalyzerExecutionError,
    AnalyzerNotFoundError,
)
from lab1.feedback import BaselineFeedbackBuilder, LocalInputPreparer
from lab1.models import Submission


@pytest.fixture
def context(assignment: Assignment) -> AnalysisContext:
    return AnalysisContext(assignment=assignment, source_name="test")


def _assert_evidence_in_content(report: AnalysisReport, submission: Submission) -> None:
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


def test_analyzer_contract_for_both_required_analyzers(
    submission: Submission, context: AnalysisContext
):
    analyzers = (LengthAnalyzer(), TemplateAnalyzer())

    for analyzer in analyzers:
        report = analyzer.analyze(submission, context)

        assert report.analyzer_id
        assert report.analyzer_version
        assert report.submission_id == submission.submission_id
        assert report.assignment_id == submission.assignment_id
        assert report.rubric_feedback
        assert isinstance(report.evidence, tuple)
        if report.similarity is not None:
            assert 0.0 <= report.similarity <= 1.0
        _assert_evidence_in_content(report, submission)


def test_length_analyzer_counts_non_empty_lines(
    submission: Submission, context: AnalysisContext
):
    report = LengthAnalyzer().analyze(submission, context)

    assert report.analyzer_id == "length"
    assert report.analyzer_version == "1.0.0"
    assert report.score is None
    assert report.similarity is None
    assert report.metadata["text_non_empty_lines"] == 2
    assert report.metadata["code_non_empty_lines"] == 3
    assert report.metadata["total_non_empty_lines"] == 5
    assert "score=null" in report.rubric_feedback
    _assert_evidence_in_content(report, submission)


def test_template_analyzer_finds_exact_allowed_lines(
    submission: Submission, context: AnalysisContext
):
    report = TemplateAnalyzer().analyze(submission, context)

    assert report.analyzer_id == "template"
    assert report.analyzer_version == "1.0.0"
    assert report.similarity == 1.0
    assert report.score is None
    assert len(report.evidence) == 2
    assert {item.source for item in report.evidence} == {"code"}
    assert [(item.line_start, item.line_end) for item in report.evidence] == [
        (1, 1),
        (3, 3),
    ]
    assert "allowed" in report.rubric_feedback.lower()
    _assert_evidence_in_content(report, submission)


def test_template_analyzer_does_not_match_substrings(
    parser, valid_payload, context: AnalysisContext
):
    valid_payload["content"]["code"] = (
        "def solve(data):\n    return result_extra"
    )
    submission = parser.parse_mapping(valid_payload)

    report = TemplateAnalyzer().analyze(submission, context)

    assert report.similarity == 0.5
    assert [(item.line_start, item.line_end) for item in report.evidence] == [(1, 1)]
    _assert_evidence_in_content(report, submission)


def test_template_evidence_uses_original_line_numbers(
    parser, valid_payload, context: AnalysisContext
):
    valid_payload["content"]["code"] = (
        "\n\ndef solve(data):\n    return result"
    )
    submission = parser.parse_mapping(valid_payload)

    report = TemplateAnalyzer().analyze(submission, context)

    assert [(item.line_start, item.line_end) for item in report.evidence] == [
        (3, 3),
        (4, 4),
    ]
    _assert_evidence_in_content(report, submission)


def test_template_analyzer_without_templates(
    submission: Submission, assignment: Assignment
):
    context = AnalysisContext(
        assignment=assignment.model_copy(update={"allowed_templates": ()})
    )

    report = TemplateAnalyzer().analyze(submission, context)

    assert report.similarity == 0.0
    assert report.evidence == ()


def test_ai_declaration_analyzer_requires_non_empty_declaration(
    parser, valid_payload, context: AnalysisContext
):
    valid_payload["ai_declaration"] = {"used": True, "tools": [], "details": ""}
    submission = parser.parse_mapping(valid_payload)

    report = AIDeclarationAnalyzer().analyze(submission, context)

    assert report.analyzer_id == "ai-declaration"
    assert report.metadata["used"] is True
    assert report.metadata["complete"] is False
    assert "required" in report.rubric_feedback.lower()
    assert report.evidence == ()


def test_ai_declaration_analyzer_accepts_details(
    parser, valid_payload, context: AnalysisContext
):
    valid_payload["ai_declaration"] = {
        "used": True,
        "tools": [],
        "details": "Used for testing.",
    }
    submission = parser.parse_mapping(valid_payload)

    report = AIDeclarationAnalyzer().analyze(submission, context)

    assert report.metadata["complete"] is True


def test_ai_declaration_analyzer_accepts_used_false(
    parser, valid_payload, context: AnalysisContext
):
    valid_payload["ai_declaration"] = {"used": False, "tools": [], "details": ""}
    submission = parser.parse_mapping(valid_payload)

    report = AIDeclarationAnalyzer().analyze(submission, context)

    assert report.metadata["complete"] is True
    assert "used=false" in report.rubric_feedback.lower()


def test_requirements_analyzer_checks_sections(
    submission: Submission, assignment: Assignment
):
    strict_assignment = assignment.model_copy(
        update={"required_sections": ("manifest",), "min_non_empty_lines": 3}
    )
    context = AnalysisContext(assignment=strict_assignment)

    report = RequirementsAnalyzer().analyze(submission, context)

    assert report.score == 0.0
    assert report.metadata["missing_sections"] == ["manifest"]


def test_requirements_analyzer_passes_when_requirements_met(
    parser, valid_payload, assignment: Assignment
):
    valid_payload["content"]["text"] += "\nManifest is present."
    submission = parser.parse_mapping(valid_payload)
    strict_assignment = assignment.model_copy(
        update={"required_sections": ("manifest",), "min_non_empty_lines": 3}
    )
    context = AnalysisContext(assignment=strict_assignment)

    report = RequirementsAnalyzer().analyze(submission, context)

    assert report.score == 1.0
    assert report.metadata["missing_sections"] == []


def test_local_input_preparer_separates_sources_and_features(
    submission: Submission, context: AnalysisContext
):
    ml_config = PipelineConfig(
        mode=AnalysisMode.ML, feature_schema_version="features-v1"
    )
    ml_input = LocalInputPreparer(ml_config).prepare(submission, context)

    assert ml_input.text == submission.content.text
    assert ml_input.code == submission.content.code
    assert ml_input.prompt is None
    assert ml_input.feature_schema_version == "features-v1"
    assert set(ml_input.features) == {
        "text_chars",
        "code_chars",
        "text_non_empty_lines",
        "code_non_empty_lines",
    }
    assert "ChatGPT" not in str(ml_input.features)

    llm_config = PipelineConfig(
        mode=AnalysisMode.LLM, prompt_template_version="prompt-v1"
    )
    llm_input = LocalInputPreparer(llm_config).prepare(submission, context)

    assert llm_input.prompt is not None
    assert llm_input.features == {}
    assert llm_input.prompt_template_version == "prompt-v1"
    assert "ChatGPT" not in llm_input.prompt


@pytest.mark.parametrize(
    "config",
    [
        PipelineConfig(mode=AnalysisMode.ML, feature_schema_version="features-v1"),
        PipelineConfig(mode=AnalysisMode.LLM, prompt_template_version="prompt-v1"),
    ],
)
def test_model_stub_is_deterministic(
    config: PipelineConfig, submission: Submission, context: AnalysisContext
):
    analyzer = ModelStubAnalyzer(
        config=config,
        preparer=LocalInputPreparer(config),
        feedback=BaselineFeedbackBuilder(),
    )

    first = analyzer.analyze(submission, context)
    second = analyzer.analyze(submission, context)

    assert first.analyzer_id == "model-stub"
    assert first.analyzer_version == "1.0.0"
    assert first.metadata["config_hash"] == config.config_hash
    assert first.metadata["mode"] == config.mode.value
    assert first.model_dump(mode="json") == second.model_dump(mode="json")


def test_model_stub_records_mode_specific_version(
    submission: Submission, context: AnalysisContext
):
    llm_config = PipelineConfig(
        mode=AnalysisMode.LLM, prompt_template_version="prompt-v1"
    )
    llm_report = ModelStubAnalyzer(
        config=llm_config,
        preparer=LocalInputPreparer(llm_config),
        feedback=BaselineFeedbackBuilder(),
    ).analyze(submission, context)

    assert llm_report.metadata["prompt_template_version"] == "prompt-v1"
    assert llm_report.metadata["feature_schema_version"] is None

    ml_config = PipelineConfig(
        mode=AnalysisMode.ML, feature_schema_version="features-v1"
    )
    ml_report = ModelStubAnalyzer(
        config=ml_config,
        preparer=LocalInputPreparer(ml_config),
        feedback=BaselineFeedbackBuilder(),
    ).analyze(submission, context)

    assert ml_report.metadata["feature_schema_version"] == "features-v1"
    assert ml_report.metadata["prompt_template_version"] is None


def test_analyzer_error_is_wrapped(submission: Submission, context: AnalysisContext):
    class FailingAnalyzer:
        def analyze(self, submission, context):
            raise RuntimeError("boom")

    registry = AnalyzerRegistry()
    registry.register("failing", FailingAnalyzer)
    service = AnalysisService(registry)

    with pytest.raises(AnalyzerExecutionError) as exc_info:
        service.analyze(submission, context, ["failing"])

    assert exc_info.value.code == "analyzer_execution_error"
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_unknown_analyzer_is_reported(
    submission: Submission, context: AnalysisContext
):
    service = AnalysisService(AnalyzerRegistry())

    with pytest.raises(AnalyzerNotFoundError) as exc_info:
        service.analyze(submission, context, ["missing"])

    assert exc_info.value.field == "analyzer_id"


def test_report_with_wrong_analyzer_id_is_rejected(
    submission: Submission, context: AnalysisContext
):
    class WrongIdAnalyzer:
        def analyze(self, submission, context):
            return AnalysisReport(
                analyzer_id="other",
                analyzer_version="1.0.0",
                submission_id=submission.submission_id,
                assignment_id=submission.assignment_id,
                rubric_feedback="wrong id",
            )

    registry = AnalyzerRegistry()
    registry.register("expected", WrongIdAnalyzer)
    service = AnalysisService(registry)

    with pytest.raises(AnalyzerContractError):
        service.analyze(submission, context, ["expected"])


def test_third_analyzer_registers_without_service_change(
    submission: Submission, context: AnalysisContext
):
    registry = AnalyzerRegistry()
    registry.register(LengthAnalyzer.analyzer_id, LengthAnalyzer)
    service = AnalysisService(registry)

    first = service.analyze(submission, context, [LengthAnalyzer.analyzer_id])
    assert [report.analyzer_id for report in first] == ["length"]

    registry.register(AIDeclarationAnalyzer.analyzer_id, AIDeclarationAnalyzer)
    second = service.analyze(
        submission,
        context,
        [LengthAnalyzer.analyzer_id, AIDeclarationAnalyzer.analyzer_id],
    )

    assert [report.analyzer_id for report in second] == [
        "length",
        "ai-declaration",
    ]


def test_default_registry_contains_third_analyzer():
    registry = build_default_registry()

    assert "length" in registry
    assert "template" in registry
    assert "ai-declaration" in registry


def test_service_contains_no_isinstance_selection():
    source = inspect.getsource(AnalysisService)

    assert "isinstance" not in source


def test_analysis_does_not_mutate_submission_or_context(
    submission: Submission, context: AnalysisContext
):
    before_submission = submission.model_dump(mode="json")
    before_assignment = context.assignment.model_dump(mode="json")
    registry = build_default_registry(
        PipelineConfig(mode=AnalysisMode.ML, feature_schema_version="features-v1")
    )

    AnalysisService(registry).analyze_all(submission, context)

    assert submission.model_dump(mode="json") == before_submission
    assert context.assignment.model_dump(mode="json") == before_assignment


def test_analysis_report_metadata_is_immutable(
    submission: Submission, context: AnalysisContext
):
    report = LengthAnalyzer().analyze(submission, context)

    with pytest.raises(TypeError):
        report.metadata["injected"] = 1  # type: ignore[index]

    dumped = report.model_dump(mode="json")
    assert isinstance(dumped["metadata"], dict)
    assert dumped["metadata"]["total_non_empty_lines"] == 5


def test_evidence_rejects_reversed_range():
    with pytest.raises(ValidationError):
        Evidence(source="text", line_start=2, line_end=1)


def test_report_requires_analyzer_identity():
    with pytest.raises(ValidationError):
        AnalysisReport(
            analyzer_id="",
            analyzer_version="1.0.0",
            submission_id="s",
            assignment_id="a",
            rubric_feedback="x",
        )


def test_registry_rejects_invalid_registrations():
    registry = AnalyzerRegistry()

    with pytest.raises(ValueError, match="analyzer_id"):
        registry.register("   ", LengthAnalyzer)
    with pytest.raises(TypeError, match="callable"):
        registry.register("not-callable", object())  # type: ignore[arg-type]

    registry.register(LengthAnalyzer.analyzer_id, LengthAnalyzer)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(LengthAnalyzer.analyzer_id, LengthAnalyzer)

    registry.register(LengthAnalyzer.analyzer_id, TemplateAnalyzer, replace=True)
    assert registry.create(LengthAnalyzer.analyzer_id).analyzer_id == "template"


def test_registry_rejects_factory_without_analyze():
    registry = AnalyzerRegistry()
    registry.register("bad-factory", lambda: object())

    with pytest.raises(AnalyzerContractError) as exc_info:
        registry.create("bad-factory")

    assert exc_info.value.field == "analyzer_id"


def test_service_exposes_its_registry():
    registry = AnalyzerRegistry()

    assert AnalysisService(registry).registry is registry


def test_service_reraises_domain_analyzer_errors(
    submission: Submission, context: AnalysisContext
):
    class DomainFailingAnalyzer:
        def analyze(self, submission, context):
            raise AnalyzerNotFoundError("domain failure", field="analyzer_id")

    registry = AnalyzerRegistry()
    registry.register("domain-failing", DomainFailingAnalyzer)

    with pytest.raises(AnalyzerNotFoundError):
        AnalysisService(registry).analyze(submission, context, ["domain-failing"])


def test_service_rejects_report_without_identity(
    submission: Submission, context: AnalysisContext
):
    class IdentitylessAnalyzer:
        def analyze(self, submission, context):
            return object()

    registry = AnalyzerRegistry()
    registry.register("identityless", IdentitylessAnalyzer)

    with pytest.raises(AnalyzerContractError, match="analyzer_id/analyzer_version"):
        AnalysisService(registry).analyze(submission, context, ["identityless"])


def test_service_rejects_report_like_namespace(
    submission: Submission, context: AnalysisContext
):
    class NamespaceAnalyzer:
        def analyze(self, submission, context):
            return SimpleNamespace(
                analyzer_id="namespace", analyzer_version="1.0.0"
            )

    registry = AnalyzerRegistry()
    registry.register("namespace", NamespaceAnalyzer)

    with pytest.raises(AnalyzerContractError, match="AnalysisReport"):
        AnalysisService(registry).analyze(submission, context, ["namespace"])


def test_service_rejects_blank_analyzer_version(
    submission: Submission, context: AnalysisContext
):
    class BlankVersionAnalyzer:
        def analyze(self, submission, context):
            return AnalysisReport(
                analyzer_id="blank-version",
                analyzer_version=" ",
                submission_id=submission.submission_id,
                assignment_id=submission.assignment_id,
                rubric_feedback="blank version",
            )

    registry = AnalyzerRegistry()
    registry.register("blank-version", BlankVersionAnalyzer)

    with pytest.raises(AnalyzerContractError, match="empty analyzer_version"):
        AnalysisService(registry).analyze(submission, context, ["blank-version"])


def test_template_analyzer_reports_no_match_with_configured_templates(
    parser, valid_payload, context: AnalysisContext
):
    valid_payload["content"]["text"] = "no template here"
    valid_payload["content"]["code"] = "print('different')"
    submission = parser.parse_mapping(valid_payload)

    report = TemplateAnalyzer().analyze(submission, context)

    assert report.similarity == 0.0
    assert report.evidence == ()
    assert "no exact" in report.rubric_feedback.lower()


def test_length_analyzer_handles_blank_and_trailing_blank_content(
    parser, valid_payload, context: AnalysisContext
):
    valid_payload["content"]["text"] = "\n   \n"
    valid_payload["content"]["code"] = "code line\n   \n"
    submission = parser.parse_mapping(valid_payload)

    report = LengthAnalyzer().analyze(submission, context)

    assert report.metadata["text_non_empty_lines"] == 0
    assert report.metadata["code_non_empty_lines"] == 1
    assert report.metadata["total_non_empty_lines"] == 1
    assert [(e.source, e.line_start, e.line_end) for e in report.evidence] == [
        ("code", 1, 1)
    ]


def test_length_analyzer_handles_content_ending_with_non_empty_line(
    parser, valid_payload, context: AnalysisContext
):
    valid_payload["content"]["text"] = "first\n\nthird"
    valid_payload["content"]["code"] = "only line"
    submission = parser.parse_mapping(valid_payload)

    report = LengthAnalyzer().analyze(submission, context)

    assert [(e.source, e.line_start, e.line_end) for e in report.evidence] == [
        ("text", 1, 1),
        ("text", 3, 3),
        ("code", 1, 1),
    ]
