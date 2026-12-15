"""Эксперимент ЛР2: Train/Test, порог, классификатор и разбор ошибок."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lab1.assignments import AssignmentCatalog

from .corpus import (
    CorpusError,
    PairRecord,
    check_no_content_overlap,
    iter_submissions,
    read_pairs,
)
from .generator import ALLOWED_TEMPLATES, CORPUS_SEED
from .pairs import (
    Evaluation,
    PairScore,
    build_pair_score,
    evaluate,
    evaluate_model,
    select_threshold,
    train_logistic_regression,
)
from .tfidf import TfIdfAnalyzer
from .tokenizer import EvidenceRange, TokenAnalyzer


@dataclass(frozen=True)
class ErrorCase:
    kind: str
    pair_id: str
    family_id: str
    derivation_relation: bool
    template_only: bool
    score: float | None
    score_jaccard: float | None
    score_tfidf: float | None
    predicted_baseline: bool
    predicted_model: bool
    evidence_1: tuple[EvidenceRange, ...]
    evidence_2: tuple[EvidenceRange, ...]
    explanation: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "pair_id": self.pair_id,
            "family_id": self.family_id,
            "derivation_relation": self.derivation_relation,
            "template_only": self.template_only,
            "score": self.score,
            "score_jaccard": self.score_jaccard,
            "score_tfidf": self.score_tfidf,
            "predicted_baseline": self.predicted_baseline,
            "predicted_model": self.predicted_model,
            "evidence_1": [item.as_dict() for item in self.evidence_1],
            "evidence_2": [item.as_dict() for item in self.evidence_2],
            "explanation": self.explanation,
        }


DEFAULT_ASSIGNMENTS_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "assignments.json"
)
REPORT_VERSION = "lab2-report-v1"
THRESHOLD_RULE = "max_f1_on_train"


def load_assignment_templates(
    path: str | Path | None = None,
    *,
    assignment_id: str = "lab2-similarity",
    allow_custom_templates: bool = False,
) -> tuple[str, ...]:
    """Берёт allowed_templates из каталога заданий.

    По умолчанию требует совпадения с ``generator.ALLOWED_TEMPLATES``: корпус
    генерируется по этому шаблону, и расхождение должно быть явным.
    """

    catalog = AssignmentCatalog.from_file(path or DEFAULT_ASSIGNMENTS_PATH)
    templates = tuple(catalog.get(assignment_id).allowed_templates)
    if not allow_custom_templates and templates != ALLOWED_TEMPLATES:
        raise ValueError(
            "assignments.json templates differ from generator.ALLOWED_TEMPLATES; "
            "regenerate the corpus or pass allow_custom_templates=True"
        )
    return templates


@dataclass(frozen=True)
class ReviewDecision:
    pair_id: str
    score: float | None
    undefined: bool
    review_required: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "score": self.score,
            "undefined": self.undefined,
            "review_required": self.review_required,
        }


@dataclass(frozen=True)
class ExperimentResult:
    seed: int
    threshold: float
    train_pair_ids: tuple[str, ...]
    test_pair_ids: tuple[str, ...]
    train_families: tuple[str, ...]
    test_families: tuple[str, ...]
    baseline_train: Evaluation
    baseline_test: Evaluation
    model_train: Evaluation
    model_test: Evaluation
    model_kind: str
    model_coefficients: tuple[float, ...]
    model_intercept: float
    feature_names: tuple[str, ...]
    undefined_test: int
    review_required_test: tuple[str, ...]
    review_required_count: int
    review_table: tuple[ReviewDecision, ...]
    config: dict[str, Any]
    config_hash: str
    tfidf_documents: int
    tfidf_vocabulary: int
    error_cases: tuple[ErrorCase, ...]
    fingerprint: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "threshold": self.threshold,
            "train_pair_ids": list(self.train_pair_ids),
            "test_pair_ids": list(self.test_pair_ids),
            "train_families": list(self.train_families),
            "test_families": list(self.test_families),
            "baseline_train": self.baseline_train.as_dict(),
            "baseline_test": self.baseline_test.as_dict(),
            "model_train": self.model_train.as_dict(),
            "model_test": self.model_test.as_dict(),
            "model": {
                "kind": self.model_kind,
                "coefficients": list(self.model_coefficients),
                "intercept": self.model_intercept,
                "feature_names": list(self.feature_names),
            },
            "undefined_test": self.undefined_test,
            "review_required_test": list(self.review_required_test),
            "review_required_count": self.review_required_count,
            "review_table": [item.as_dict() for item in self.review_table],
            "config": self.config,
            "config_hash": self.config_hash,
            "tfidf": {
                "documents": self.tfidf_documents,
                "vocabulary": self.tfidf_vocabulary,
            },
            "error_cases": [case.as_dict() for case in self.error_cases],
            "fingerprint": self.fingerprint,
        }


def _fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _error_cases(
    test_scores: Sequence[PairScore],
    threshold: float,
    model,
) -> tuple[ErrorCase, ...]:
    baseline_predictions = [
        score.score is not None and score.score >= threshold
        for score in test_scores
    ]
    model_predictions = model.predict(test_scores)
    cases: dict[str, ErrorCase] = {}
    for score, baseline_predicted, model_predicted in zip(
        test_scores, baseline_predictions, model_predictions
    ):
        kind: str | None = None
        if model_predicted and not score.derivation_relation:
            kind = (
                "template_false_positive"
                if score.template_only
                else "false_positive"
            )
        elif not model_predicted and score.derivation_relation:
            kind = "false_negative"
        elif baseline_predicted and not score.derivation_relation:
            kind = "baseline_false_positive"
        elif not baseline_predicted and score.derivation_relation:
            kind = "baseline_false_negative"

        if kind is None:
            continue
        if kind == "template_false_positive":
            explanation = (
                "Срабатывание на общем разрешённом шаблоне и близком "
                "boilerplate: это сигнал для ручного разбора, а не вывод "
                "о нарушении."
            )
        elif kind.endswith("false_positive"):
            explanation = (
                "Независимые решения получили высокий score из-за общих "
                "конструкций; порог следует перепроверять на новом корпусе."
            )
        else:
            explanation = (
                "Сходство ниже порога при наличии учебного отношения; "
                "возможны переименование и изменение структуры."
            )
        cases[score.pair_id] = ErrorCase(
            kind=kind,
            pair_id=score.pair_id,
            family_id=score.family_id,
            derivation_relation=score.derivation_relation,
            template_only=score.template_only,
            score=score.score,
            score_jaccard=score.score_jaccard,
            score_tfidf=score.score_tfidf,
            predicted_baseline=baseline_predicted,
            predicted_model=model_predicted,
            evidence_1=score.evidence_1,
            evidence_2=score.evidence_2,
            explanation=explanation,
        )

    priority = {
        "template_false_positive": 0,
        "false_positive": 1,
        "false_negative": 2,
        "baseline_false_positive": 3,
        "baseline_false_negative": 4,
    }
    return tuple(
        sorted(cases.values(), key=lambda case: (priority[case.kind], case.pair_id))
    )


@dataclass(frozen=True)
class _CollectedScores:
    train_scores: tuple[PairScore, ...]
    test_scores: tuple[PairScore, ...]
    train_pair_ids: tuple[str, ...]
    test_pair_ids: tuple[str, ...]
    train_families: tuple[str, ...]
    test_families: tuple[str, ...]


def _fit_tfidf(
    loader: Callable[[], Iterable[PairRecord]],
    analyzer: TokenAnalyzer,
) -> TfIdfAnalyzer:
    train_pairs = (pair for pair in loader() if pair.split == "train")
    return TfIdfAnalyzer().fit_submissions(
        iter_submissions(train_pairs), analyzer
    )


def _collect_scores(
    loader: Callable[[], Iterable[PairRecord]],
    analyzer: TokenAnalyzer,
    tfidf: TfIdfAnalyzer,
) -> _CollectedScores:
    train_scores: list[PairScore] = []
    test_scores: list[PairScore] = []
    train_ids: list[str] = []
    test_ids: list[str] = []
    train_families: set[str] = set()
    test_families: set[str] = set()
    for pair in loader():
        score = build_pair_score(pair, analyzer, tfidf)
        if pair.split == "train":
            train_scores.append(score)
            train_ids.append(pair.pair_id)
            train_families.add(pair.family_id)
        else:
            test_scores.append(score)
            test_ids.append(pair.pair_id)
            test_families.add(pair.family_id)
    if not train_scores or not test_scores:
        raise ValueError("corpus must contain both train and test pairs")
    overlap = train_families & test_families
    if overlap:
        raise CorpusError(
            "family_id appears in both splits: " + ", ".join(sorted(overlap))
        )
    return _CollectedScores(
        train_scores=tuple(train_scores),
        test_scores=tuple(test_scores),
        train_pair_ids=tuple(sorted(train_ids)),
        test_pair_ids=tuple(sorted(test_ids)),
        train_families=tuple(sorted(train_families)),
        test_families=tuple(sorted(test_families)),
    )


def _build_result(
    collected: _CollectedScores,
    tfidf: TfIdfAnalyzer,
    *,
    seed: int,
    config: dict[str, Any],
    config_hash: str,
) -> ExperimentResult:
    selection = select_threshold(collected.train_scores)
    model = train_logistic_regression(collected.train_scores, seed=seed)
    error_cases = _error_cases(
        collected.test_scores, selection.threshold, model
    )
    baseline_test = evaluate(
        collected.test_scores, threshold=selection.threshold
    )
    model_train = evaluate_model(collected.train_scores, model)
    model_test = evaluate_model(collected.test_scores, model)
    undefined_test = sum(
        1 for score in collected.test_scores if score.undefined
    )
    review_table = tuple(
        ReviewDecision(
            pair_id=score.pair_id,
            score=score.score,
            undefined=score.undefined,
            review_required=(
                score.score is not None and score.score >= selection.threshold
            ),
        )
        for score in collected.test_scores
    )
    review_required_test = tuple(
        item.pair_id for item in review_table if item.review_required
    )

    payload: dict[str, Any] = {
        "seed": seed,
        "threshold": selection.threshold,
        "train_pair_ids": list(collected.train_pair_ids),
        "test_pair_ids": list(collected.test_pair_ids),
        "train_families": list(collected.train_families),
        "test_families": list(collected.test_families),
        "baseline_train": selection.train_evaluation.as_dict(),
        "baseline_test": baseline_test.as_dict(),
        "model_train": model_train.as_dict(),
        "model_test": model_test.as_dict(),
        "model": {
            "kind": type(model).__name__,
            "coefficients": list(model.coefficients),
            "intercept": model.intercept,
            "feature_names": list(model.feature_names),
        },
        "undefined_test": undefined_test,
        "review_required_test": list(review_required_test),
        "review_required_count": len(review_required_test),
        "review_table": [item.as_dict() for item in review_table],
        "config": config,
        "config_hash": config_hash,
        "tfidf": {
            "documents": tfidf.document_count,
            "vocabulary": tfidf.vocabulary_size,
        },
        "error_cases": [case.as_dict() for case in error_cases],
    }

    return ExperimentResult(
        seed=seed,
        threshold=selection.threshold,
        train_pair_ids=collected.train_pair_ids,
        test_pair_ids=collected.test_pair_ids,
        train_families=collected.train_families,
        test_families=collected.test_families,
        baseline_train=selection.train_evaluation,
        baseline_test=baseline_test,
        model_train=model_train,
        model_test=model_test,
        model_kind=type(model).__name__,
        model_coefficients=model.coefficients,
        model_intercept=model.intercept,
        feature_names=model.feature_names,
        undefined_test=undefined_test,
        review_required_test=review_required_test,
        review_required_count=len(review_required_test),
        review_table=review_table,
        config=config,
        config_hash=config_hash,
        tfidf_documents=tfidf.document_count,
        tfidf_vocabulary=tfidf.vocabulary_size,
        error_cases=error_cases,
        fingerprint=_fingerprint(payload),
    )


def _run(
    loader: Callable[[], Iterable[PairRecord]],
    *,
    seed: int,
    assignment_catalog_path: str | Path | None = None,
    allow_custom_templates: bool = False,
) -> ExperimentResult:
    templates = load_assignment_templates(
        assignment_catalog_path,
        allow_custom_templates=allow_custom_templates,
    )
    analyzer = TokenAnalyzer(templates)
    check_no_content_overlap(loader())
    tfidf = _fit_tfidf(loader, analyzer)
    collected = _collect_scores(loader, analyzer, tfidf)
    config: dict[str, Any] = {
        "allowed_templates": list(templates),
        "ngram_range": list(tfidf.ngram_range),
        "threshold_rule": THRESHOLD_RULE,
        "seed": seed,
        "report_version": REPORT_VERSION,
    }
    config_hash = _fingerprint(config)
    return _build_result(
        collected,
        tfidf,
        seed=seed,
        config=config,
        config_hash=config_hash,
    )


def run_experiment(
    pairs: Sequence[PairRecord],
    *,
    seed: int = CORPUS_SEED,
    assignment_catalog_path: str | Path | None = None,
    allow_custom_templates: bool = False,
) -> ExperimentResult:
    """Запускает эксперимент на фиксированном разбиении.

    Для файлового корпуса используйте ``run_experiment_from_path``: он
    перечитывает JSONL с диска и не держит в памяти полные коды.
    """

    return _run(
        lambda: iter(pairs),
        seed=seed,
        assignment_catalog_path=assignment_catalog_path,
        allow_custom_templates=allow_custom_templates,
    )


def run_experiment_from_path(
    path: str | Path,
    *,
    seed: int = CORPUS_SEED,
    assignment_catalog_path: str | Path | None = None,
    allow_custom_templates: bool = False,
) -> ExperimentResult:
    """Потоковый вариант: файл перечитывается для fit и сбора PairScore."""

    return _run(
        lambda: read_pairs(path),
        seed=seed,
        assignment_catalog_path=assignment_catalog_path,
        allow_custom_templates=allow_custom_templates,
    )


def write_experiment_artifacts(
    result: ExperimentResult, output_dir: str | Path
) -> dict[str, Path]:
    """Сохраняет параметры, метрики, разбиение и ошибки в JSON."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = result.as_dict()
    split = {
        "seed": result.seed,
        "train_families": list(result.train_families),
        "test_families": list(result.test_families),
        "train_pair_ids": list(result.train_pair_ids),
        "test_pair_ids": list(result.test_pair_ids),
        "review_required_test": list(result.review_required_test),
        "review_required_count": result.review_required_count,
        "config": result.config,
        "config_hash": result.config_hash,
    }
    files = {
        "experiment": output / "experiment.json",
        "metrics": output / "metrics.json",
        "split": output / "split.json",
        "errors": output / "errors.json",
    }
    documents = {
        "experiment": payload,
        "metrics": {
            "baseline_train": payload["baseline_train"],
            "baseline_test": payload["baseline_test"],
            "model_train": payload["model_train"],
            "model_test": payload["model_test"],
            "undefined_test": payload["undefined_test"],
        },
        "split": split,
        "errors": payload["error_cases"],
    }
    for name, path in files.items():
        path.write_text(
            json.dumps(documents[name], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return files
