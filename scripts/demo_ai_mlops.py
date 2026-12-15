#!/usr/bin/env python3
"""Демонстрация функционала ЛР 1 для основного варианта AI и MLOps.

Скрипт использует только публичный API пакета и реальные файлы из data/.
Запуск:  .venv/bin/python scripts/demo_ai_mlops.py

Каждый блок соответствует требованию из PDF и печатает наблюдаемый
результат. В конце — сводка PASS/FAIL.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import re
import tempfile
from dataclasses import replace
from pathlib import Path

from lab1.analysis import (
    AIDeclarationAnalyzer,
    AnalysisContext,
    AnalysisReport,
    AnalysisService,
    AnalyzerRegistry,
    LengthAnalyzer,
    ModelStubAnalyzer,
    TemplateAnalyzer,
    build_default_registry,
)
from lab1.assignments import AssignmentCatalog
from lab1.config import AnalysisMode, BaselineModel, PipelineConfig
from lab1.corpus import CorpusRecord
from lab1.exceptions import (
    AnalyzerContractError,
    AnalyzerExecutionError,
    SubmissionConflictError,
    SubmissionFormatError,
    SubmissionSchemaError,
)
from lab1.feedback import BaselineFeedbackBuilder, LocalInputPreparer
from lab1.importing import JsonlImporter
from lab1.intake import SubmissionIntakeService
from lab1.manifest import build_manifest
from lab1.models import Submission
from lab1.parser import SubmissionParser
from lab1.repository import InMemorySubmissionRepository
from lab1.sources import InMemorySubmissionSource, JSONLSubmissionSource

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

passed = 0


def check(condition: bool, message: str) -> None:
    global passed
    if not condition:
        raise AssertionError(message)
    passed += 1
    print(f"  PASS  {message}")


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def load_payloads() -> list[dict]:
    return [
        json.loads(line)
        for line in (DATA / "submissions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = SubmissionParser()
    catalog = AssignmentCatalog.from_file(DATA / "assignments.json")
    payloads = load_payloads()

    # ------------------------------------------------------------------
    section("A. Приём и валидация (этап А)")
    repository = InMemorySubmissionRepository()
    intake = SubmissionIntakeService(repository)

    first = intake.submit(copy.deepcopy(payloads[0]))
    check(first.status == "accepted", f"корректная запись принята: {first.submission.submission_id}")
    check(
        re.fullmatch(r"[0-9a-f]{64}", first.content_hash) is not None,
        f"SHA-256 содержимого: {first.content_hash[:16]}...",
    )

    duplicate = intake.submit(copy.deepcopy(payloads[0]))
    check(duplicate.status == "duplicate", "повтор с тем же хешем -> duplicate")
    check(len(repository) == 1, "дубликат не увеличил число сдач (repository size=1)")

    conflicting = copy.deepcopy(payloads[0])
    conflicting["content"]["text"] = "другой текст"
    try:
        intake.submit(conflicting)
        raise AssertionError("ожидался SubmissionConflictError")
    except SubmissionConflictError as exc:
        check(
            exc.code == "submission_conflict" and exc.field == "submission_id",
            f"тот же id + другой контент -> {exc.code} (field={exc.field})",
        )
    stored = repository.get(payloads[0]["submission_id"])
    check(
        stored is not None and stored.content.text == payloads[0]["content"]["text"],
        "конфликт не перезаписал исходную запись",
    )

    def expect_schema_error(mutator, expected_field: str, label: str) -> None:
        payload = copy.deepcopy(payloads[0])
        payload["submission_id"] = f"probe-{expected_field}"
        mutator(payload)
        try:
            parser.parse_mapping(payload)
            raise AssertionError(f"ожидалась ошибка схемы: {label}")
        except SubmissionSchemaError as exc:
            check(
                exc.code == "submission_schema_error" and exc.field == expected_field,
                f"{label} -> {exc.code} (field={exc.field})",
            )

    expect_schema_error(
        lambda p: p.update(submitted_at="2026-02-10T12:00:00"),
        "submitted_at",
        "timestamp без зоны",
    )
    expect_schema_error(
        lambda p: p.update(student_id=""),
        "student_id",
        "пустой student_id",
    )
    expect_schema_error(
        lambda p: p.update(unexpected="value"),
        "unexpected",
        "неизвестное поле",
    )

    try:
        parser.parse_json('{"submission_id":')
        raise AssertionError("ожидался SubmissionFormatError")
    except SubmissionFormatError as exc:
        check(
            exc.code == "submission_format_error" and exc.field == "$",
            f"повреждённый JSON -> {exc.code} (field={exc.field})",
        )

    snapshot = copy.deepcopy(payloads[0])
    parser.parse_mapping(payloads[0])
    check(payloads[0] == snapshot, "входной mapping не изменён парсером")

    # ------------------------------------------------------------------
    section("A. Импорт корпуса и manifest (AI/MLOps)")
    repo2 = InMemorySubmissionRepository()
    importer = JsonlImporter(
        SubmissionIntakeService(repo2), processing_version="lab1-v1"
    )
    report = importer.import_file(DATA / "invalid_submissions.jsonl")
    check(
        len(report.accepted) == 1 and len(report.duplicate) == 1 and len(report.errors) == 6,
        "повреждённые/неверные строки не остановили импорт: "
        f"accepted={len(report.accepted)} duplicate={len(report.duplicate)} errors={len(report.errors)}",
    )
    check(report.errors[0].line_number == 1, "ошибка формата привязана к строке 1")
    check(
        any(e.line_number == 8 and e.code == "submission_conflict" for e in report.errors),
        "конфликт в строке 8 попал в errors",
    )
    check(
        [e.line_number for e in report.errors] == [1, 2, 3, 4, 5, 8],
        "номера строк ошибок: " + str([e.line_number for e in report.errors]),
    )

    valid_report = JsonlImporter(
        SubmissionIntakeService(InMemorySubmissionRepository()),
        processing_version="lab1-v2",
    ).import_file(DATA / "submissions.jsonl")
    manifest = build_manifest(
        valid_report,
        source_file="data/submissions.jsonl",
        processing_version="lab1-v2",
        manifest_version="1.0",
    )
    check(len(manifest.entries) == 3, "manifest содержит только 3 уникальные принятые записи")
    check(
        all(re.fullmatch(r"[0-9a-f]{64}", e.content_hash) for e in manifest.entries),
        "все записи manifest содержат SHA-256",
    )
    check(
        manifest.processing_version == "lab1-v2"
        and all(e.processing_version == "lab1-v2" for e in manifest.entries),
        "версия обработки зафиксирована: lab1-v2",
    )
    print("  manifest entries:")
    for entry in manifest.entries:
        print(
            f"    {entry.submission_id:<10} line={entry.line_number} "
            f"hash={entry.content_hash[:12]}... {entry.assignment_id}"
        )

    submission = parser.parse_mapping(payloads[2])
    corpus_record = CorpusRecord.from_submission(submission, processing_version="lab1-v1")
    check(
        corpus_record.text == submission.content.text
        and corpus_record.code == submission.content.code,
        "text и code хранятся отдельно от будущих признаков",
    )
    check(dict(corpus_record.features) == {}, "features на этапе А пусты")
    check(corpus_record.label is None, "label=None: ai_declaration не используется как метка")
    try:
        replace(corpus_record, label="generated-by-ai")
        raise AssertionError("ожидался запрет label")
    except ValueError:
        check(True, "попытка использовать ai_declaration как label отклонена")

    # ------------------------------------------------------------------
    section("A. Два источника и освобождение ресурса")
    expected = [parser.parse_mapping(payload) for payload in payloads]

    jsonl_source = JSONLSubmissionSource(DATA / "submissions.jsonl")
    with jsonl_source as opened:
        check(list(opened) == expected, "JSONLSubmissionSource отдал те же 3 сдачи")
    check(jsonl_source.closed is True, "JSONL-файл закрыт после with")

    memory_source = InMemorySubmissionSource(expected)
    with memory_source as opened:
        check(list(opened) == expected, "InMemorySubmissionSource отдал те же 3 сдачи")
    check(memory_source.closed is True, "in-memory источник закрыт после with")

    early = JSONLSubmissionSource(DATA / "submissions.jsonl")
    with early:
        for _ in early:
            break
    check(early.closed is True, "файл закрыт при досрочном прекращении итерации")

    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", suffix=".jsonl", delete=False
    ) as handle:
        handle.write(json.dumps(payloads[0], ensure_ascii=False) + "\n")
        handle.write("{broken\n")
        broken_path = Path(handle.name)
    broken = JSONLSubmissionSource(broken_path)
    try:
        with broken:
            list(broken)
        raise AssertionError("ожидалась ошибка формата")
    except SubmissionFormatError as exc:
        check(
            broken.closed is True and exc.line == 2,
            "файл закрыт при ошибке; номер строки = 2",
        )
    finally:
        broken_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    section("B. Контракт Analyzer и два обязательных анализатора")
    assignment = catalog.get("lab1-ai-mlops")
    context = AnalysisContext(assignment=assignment, source_name="jsonl")
    submission = parser.parse_mapping(payloads[2])

    length_report = LengthAnalyzer().analyze(submission, context)
    template_report = TemplateAnalyzer().analyze(submission, context)
    for analyzer_report in (length_report, template_report):
        check(
            bool(analyzer_report.analyzer_id) and bool(analyzer_report.analyzer_version),
            f"{analyzer_report.analyzer_id}: analyzer_id/version заполнены",
        )
        check(
            analyzer_report.submission_id == submission.submission_id
            and analyzer_report.assignment_id == submission.assignment_id,
            f"{analyzer_report.analyzer_id}: идентификаторы сдачи перенесены в отчёт",
        )

    check(length_report.score is None, "LengthAnalyzer: score=null")
    check(
        length_report.metadata["total_non_empty_lines"] == 5,
        "LengthAnalyzer: непустых строк text=3, code=2, total=5",
    )
    check(
        template_report.similarity == 1.0 and len(template_report.evidence) == 2,
        "TemplateAnalyzer: найдены обе разрешённые строки, similarity=1.0",
    )
    check(
        "allowed" in template_report.rubric_feedback.lower(),
        "TemplateAnalyzer: поясняет, что совпадение разрешено",
    )
    for analyzer_report in (length_report, template_report):
        for item in analyzer_report.evidence:
            content = (
                submission.content.text
                if item.source == "text"
                else submission.content.code
            )
            lines = content.splitlines()
            ok = (
                1 <= item.line_start <= item.line_end <= len(lines)
                and item.snippet == "\n".join(lines[item.line_start - 1 : item.line_end])
            )
            check(
                ok,
                f"{analyzer_report.analyzer_id}: evidence {item.source}:"
                f"{item.line_start}-{item.line_end} внутри исходного контента",
            )

    # ------------------------------------------------------------------
    section("B. Реестр, сервис и третий анализатор (защита)")
    ml_config = PipelineConfig(mode=AnalysisMode.ML, feature_schema_version="features-v1")
    registry = build_default_registry(ml_config)
    service = AnalysisService(registry)
    reports = service.analyze_all(submission, context)
    check(
        [r.analyzer_id for r in reports]
        == ["ai-declaration", "length", "model-stub", "requirements-local", "template"],
        "сервис выбрал все анализаторы через реестр: "
        + ", ".join(r.analyzer_id for r in reports),
    )
    check("isinstance" not in inspect.getsource(AnalysisService), "в AnalysisService нет isinstance")

    incomplete = parser.parse_mapping(
        {
            **payloads[0],
            "submission_id": "probe-ai-empty",
            "ai_declaration": {"used": True, "tools": [], "details": ""},
        }
    )
    incomplete_report = AIDeclarationAnalyzer().analyze(incomplete, context)
    check(
        incomplete_report.metadata["complete"] is False,
        "used=true с пустой декларацией -> complete=False",
    )
    complete_report = AIDeclarationAnalyzer().analyze(submission, context)
    check(
        complete_report.metadata["complete"] is True,
        "used=true с непустой декларацией -> complete=True",
    )

    class ExtraAnalyzer:
        """Новый анализатор, добавленный без изменения AnalysisService."""

        analyzer_id = "extra-defense"
        analyzer_version = "0.1.0"

        def analyze(self, sub: Submission, ctx: AnalysisContext) -> AnalysisReport:
            return AnalysisReport(
                analyzer_id=self.analyzer_id,
                analyzer_version=self.analyzer_version,
                submission_id=sub.submission_id,
                assignment_id=sub.assignment_id,
                score=None,
                rubric_feedback="extra analyzer executed through registry",
            )

    extra_registry = AnalyzerRegistry()
    extra_registry.register(LengthAnalyzer.analyzer_id, LengthAnalyzer)
    extra_service = AnalysisService(extra_registry)
    extra_registry.register(ExtraAnalyzer.analyzer_id, ExtraAnalyzer)
    extra_reports = extra_service.analyze(
        submission, context, [LengthAnalyzer.analyzer_id, ExtraAnalyzer.analyzer_id]
    )
    check(
        [r.analyzer_id for r in extra_reports] == ["length", "extra-defense"],
        "третий анализатор подключён регистрацией, сервис не менялся",
    )

    class FailingAnalyzer:
        def analyze(self, sub: Submission, ctx: AnalysisContext) -> AnalysisReport:
            raise RuntimeError("boom")

    failing_registry = AnalyzerRegistry()
    failing_registry.register("failing", FailingAnalyzer)
    try:
        AnalysisService(failing_registry).analyze(submission, context, ["failing"])
        raise AssertionError("ожидался AnalyzerExecutionError")
    except AnalyzerExecutionError as exc:
        check(
            exc.code == "analyzer_execution_error" and isinstance(exc.__cause__, RuntimeError),
            "ошибка анализатора обёрнута в analyzer_execution_error",
        )

    class WrongIdAnalyzer:
        def analyze(self, sub: Submission, ctx: AnalysisContext) -> AnalysisReport:
            return AnalysisReport(
                analyzer_id="other",
                analyzer_version="1.0.0",
                submission_id=sub.submission_id,
                assignment_id=sub.assignment_id,
                rubric_feedback="wrong id",
            )

    wrong_registry = AnalyzerRegistry()
    wrong_registry.register("expected", WrongIdAnalyzer)
    try:
        AnalysisService(wrong_registry).analyze(submission, context, ["expected"])
        raise AssertionError("ожидался AnalyzerContractError")
    except AnalyzerContractError:
        check(True, "отчёт с чужим analyzer_id отклонён контрактом")

    # ------------------------------------------------------------------
    section("B. ML/LLM: config_hash, версии и детерминированный baseline")
    llm_config = PipelineConfig(
        mode=AnalysisMode.LLM, prompt_template_version="prompt-v1"
    )
    check(
        ml_config.mode is AnalysisMode.ML and llm_config.mode is AnalysisMode.LLM,
        "конфигурация поддерживает режимы ML и LLM",
    )
    check(
        ml_config.config_hash == PipelineConfig(
            mode=AnalysisMode.ML, feature_schema_version="features-v1"
        ).config_hash,
        f"config_hash детерминирован: {ml_config.config_hash[:16]}...",
    )
    check(
        ml_config.config_hash != llm_config.config_hash,
        "config_hash различается для ML и LLM",
    )

    for config in (ml_config, llm_config):
        analyzer = ModelStubAnalyzer(
            config=config,
            preparer=LocalInputPreparer(config),
            feedback=BaselineFeedbackBuilder(),
        )
        first_run = analyzer.analyze(submission, context)
        second_run = analyzer.analyze(submission, context)
        check(
            first_run.model_dump(mode="json") == second_run.model_dump(mode="json"),
            f"model-stub ({config.mode.value}): два запуска дают одинаковый отчёт",
        )
        check(
            first_run.metadata["config_hash"] == config.config_hash,
            f"model-stub ({config.mode.value}): config_hash записан в metadata",
        )

    ml_input = LocalInputPreparer(ml_config).prepare(submission, context)
    llm_input = LocalInputPreparer(llm_config).prepare(submission, context)
    check(
        ml_input.features
        and ml_input.prompt is None
        and ml_input.feature_schema_version == "features-v1",
        "ML: features отделены от text/code, prompt=None, schema=features-v1",
    )
    check(
        llm_input.prompt is not None
        and llm_input.features == {}
        and llm_input.prompt_template_version == "prompt-v1",
        "LLM: сформирован prompt, features пусты, template=prompt-v1",
    )
    check(
        "local-llm" not in llm_input.prompt
        and "Черновик README." not in llm_input.prompt,
        "ai_declaration не попадает ни в признаки, ни в prompt",
    )
    check(
        str(BaselineFeedbackBuilder().build(BaselineModel(ml_config).predict(ml_input))).startswith(
            "Baseline mode=ml"
        ),
        "FeedbackBuilder строит детерминированный текст feedback",
    )

    for label, factory in (
        ("ML без feature_schema_version", lambda: PipelineConfig(mode=AnalysisMode.ML)),
        ("LLM без prompt_template_version", lambda: PipelineConfig(mode=AnalysisMode.LLM)),
    ):
        try:
            factory()
            raise AssertionError(f"ожидалась ошибка конфигурации: {label}")
        except ValueError as exc:
            check(True, f"{label} -> ValueError: {exc}")

    # ------------------------------------------------------------------
    section("B. Неизменность входа при полном анализе")
    before_submission = submission.model_dump(mode="json")
    before_assignment = context.assignment.model_dump(mode="json")
    service.analyze_all(submission, context)
    check(
        submission.model_dump(mode="json") == before_submission,
        "AnalysisService не изменил Submission",
    )
    check(
        context.assignment.model_dump(mode="json") == before_assignment,
        "AnalysisService не изменил Assignment",
    )

    print(f"\nAll checks passed: {passed}.")
    print(
        "Это демонстрация основного варианта AI и MLOps: прием/валидация, "
        "корпус и manifest, два источника, два обязательных анализатора,\n"
        "реестр без isinstance, ML/LLM baseline с config_hash, "
        "интерфейсы подготовки входа и feedback, третий анализатор."
    )


if __name__ == "__main__":
    main()
