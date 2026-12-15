"""Признаки пары, пороговый baseline, классификатор и top-k."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from sklearn.linear_model import LogisticRegression

from .corpus import PairRecord, SubmissionView
from .generator import CORPUS_SEED
from .tfidf import TfIdfAnalyzer
from .tokenizer import (
    EvidenceRange,
    TokenAnalyzer,
    TokenComparison,
    compare_token_features,
)

FEATURE_NAMES = ("jaccard", "tfidf", "matches_template", "undefined")


class InvalidModelOutput(ValueError):
    """Модель вернула нечисловое или выходящее за [0, 1] значение."""


@dataclass(frozen=True)
class PairScore:
    pair_id: str
    family_id: str
    split: str
    submission_id_1: str
    submission_id_2: str
    student_id_1: str
    student_id_2: str
    assignment_id: str
    derivation_relation: bool
    template_only: bool
    score_jaccard: float | None
    score_tfidf: float | None
    matches_template: bool
    score: float | None
    undefined_reason: str | None
    evidence_1: tuple[EvidenceRange, ...]
    evidence_2: tuple[EvidenceRange, ...]
    template_lines_1: tuple[int, ...]
    template_lines_2: tuple[int, ...]
    error_1: str | None
    error_2: str | None

    @property
    def undefined(self) -> bool:
        return self.score is None


def build_pair_score(
    pair: PairRecord,
    analyzer: TokenAnalyzer,
    tfidf: TfIdfAnalyzer | None = None,
) -> PairScore:
    """Считает признаки пары; ``score`` — Jaccard 3-грамм.

    ``score_tfidf`` остаётся отдельным ML-признаком и не подменяет итоговый
    score. Пары одного студента и self-match получают ``score=None``.
    """

    same_submission = pair.submission_id_1 == pair.submission_id_2
    if same_submission or pair.student_id_1 == pair.student_id_2:
        return PairScore(
            pair_id=pair.pair_id,
            family_id=pair.family_id,
            split=pair.split,
            submission_id_1=pair.submission_id_1,
            submission_id_2=pair.submission_id_2,
            student_id_1=pair.student_id_1,
            student_id_2=pair.student_id_2,
            assignment_id=pair.assignment_id,
            derivation_relation=pair.derivation_relation,
            template_only=pair.template_only,
            score_jaccard=None,
            score_tfidf=None,
            matches_template=False,
            score=None,
            undefined_reason="self_match" if same_submission else "same_student_versions",
            evidence_1=(),
            evidence_2=(),
            template_lines_1=(),
            template_lines_2=(),
            error_1=None,
            error_2=None,
        )

    left = analyzer.features(pair.code_1)
    right = analyzer.features(pair.code_2)
    comparison = compare_token_features(left, right)

    tfidf_score: float | None = None
    if (
        tfidf is not None
        and tfidf.fitted
        and left.error is None
        and right.error is None
    ):
        tfidf_score = tfidf.similarity(
            left.tfidf_tokens, right.tfidf_tokens
        )

    combined = comparison.score
    reason = comparison.undefined_reason
    return PairScore(
        pair_id=pair.pair_id,
        family_id=pair.family_id,
        split=pair.split,
        submission_id_1=pair.submission_id_1,
        submission_id_2=pair.submission_id_2,
        student_id_1=pair.student_id_1,
        student_id_2=pair.student_id_2,
        assignment_id=pair.assignment_id,
        derivation_relation=pair.derivation_relation,
        template_only=pair.template_only,
        score_jaccard=comparison.score,
        score_tfidf=tfidf_score,
        matches_template=comparison.matches_template,
        score=combined,
        undefined_reason=reason,
        evidence_1=comparison.evidence_1,
        evidence_2=comparison.evidence_2,
        template_lines_1=comparison.template_lines_1,
        template_lines_2=comparison.template_lines_2,
        error_1=comparison.error_1,
        error_2=comparison.error_2,
    )


@dataclass(frozen=True)
class ConfusionMatrix:
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int

    @property
    def total(self) -> int:
        return (
            self.true_negative
            + self.false_positive
            + self.false_negative
            + self.true_positive
        )


@dataclass(frozen=True)
class Evaluation:
    matrix: ConfusionMatrix
    precision: float
    recall: float
    f1: float
    undefined_rate: float
    predicted_positive: int

    def as_dict(self) -> dict[str, object]:
        return {
            "confusion_matrix": {
                "tn": self.matrix.true_negative,
                "fp": self.matrix.false_positive,
                "fn": self.matrix.false_negative,
                "tp": self.matrix.true_positive,
            },
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "undefined_rate": self.undefined_rate,
            "predicted_positive": self.predicted_positive,
            "total": self.matrix.total,
        }


def _safe_ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate(
    scores: Sequence[PairScore],
    *,
    predictions: Sequence[bool] | None = None,
    threshold: float | None = None,
) -> Evaluation:
    """Считает матрицу ошибок и метрики на фиксированном наборе."""

    if predictions is None:
        if threshold is None:
            raise ValueError("either predictions or threshold is required")
        predictions = [
            score.score is not None and score.score >= threshold
            for score in scores
        ]
    if len(predictions) != len(scores):
        raise ValueError("predictions length must match scores length")

    tn = fp = fn = tp = 0
    for score, predicted in zip(scores, predictions):
        actual = score.derivation_relation
        if predicted and actual:
            tp += 1
        elif predicted and not actual:
            fp += 1
        elif not predicted and actual:
            fn += 1
        else:
            tn += 1

    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = _safe_ratio(2 * precision * recall, precision + recall)
    undefined = sum(1 for score in scores if score.score is None)
    return Evaluation(
        matrix=ConfusionMatrix(tn, fp, fn, tp),
        precision=precision,
        recall=recall,
        f1=f1,
        undefined_rate=_safe_ratio(undefined, len(scores)),
        predicted_positive=tp + fp,
    )


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    train_evaluation: Evaluation
    candidates_evaluated: int


def select_threshold(scores: Sequence[PairScore]) -> ThresholdSelection:
    """Выбирает порог review_required только на Train по F1."""

    candidates = sorted(
        {0.0, 1.0}
        | {score.score for score in scores if score.score is not None}
    )
    first = candidates[0]
    best_evaluation = evaluate(scores, threshold=first)
    best_threshold = first
    best_key = (
        best_evaluation.f1,
        best_evaluation.precision,
        best_evaluation.recall,
        first,
    )
    for threshold in candidates[1:]:
        evaluation = evaluate(scores, threshold=threshold)
        key = (
            evaluation.f1,
            evaluation.precision,
            evaluation.recall,
            threshold,
        )
        if key > best_key:
            best_key = key
            best_threshold = threshold
            best_evaluation = evaluation
    return ThresholdSelection(
        threshold=best_threshold,
        train_evaluation=best_evaluation,
        candidates_evaluated=len(candidates),
    )


def feature_vector(score: PairScore) -> tuple[float, ...]:
    return (
        score.score_jaccard if score.score_jaccard is not None else 0.0,
        score.score_tfidf if score.score_tfidf is not None else 0.0,
        1.0 if score.matches_template else 0.0,
        1.0 if score.score is None else 0.0,
    )


def validate_probabilities(values: Iterable[float]) -> None:
    for value in values:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise InvalidModelOutput(
                f"model returned invalid probability: {value!r}"
            )


class ConstantModel:
    """Детерминированная заглушка для вырожденного Train (один класс)."""

    def __init__(self, probability: float) -> None:
        validate_probabilities([probability])
        self.probability = probability
        self.feature_names = FEATURE_NAMES
        self.coefficients = (0.0,) * len(FEATURE_NAMES)
        self.intercept = 0.0

    def predict_proba(self, scores: Sequence[PairScore]) -> list[float]:
        return [self.probability for _ in scores]

    def predict(self, scores: Sequence[PairScore]) -> list[bool]:
        return [self.probability >= 0.5 for _ in scores]


class LogisticPairModel:
    """Логистическая регрессия на признаках пары."""

    def __init__(self, estimator: LogisticRegression) -> None:
        self._estimator = estimator
        self.feature_names = FEATURE_NAMES
        self.coefficients = tuple(float(value) for value in estimator.coef_[0])
        self.intercept = float(estimator.intercept_[0])

    def predict_proba(self, scores: Sequence[PairScore]) -> list[float]:
        matrix = [feature_vector(score) for score in scores]
        probabilities = [
            float(row[1]) for row in self._estimator.predict_proba(matrix)
        ]
        validate_probabilities(probabilities)
        return probabilities

    def predict(self, scores: Sequence[PairScore]) -> list[bool]:
        return [probability >= 0.5 for probability in self.predict_proba(scores)]


def train_logistic_regression(
    scores: Sequence[PairScore], *, seed: int = CORPUS_SEED
) -> ConstantModel | LogisticPairModel:
    """Обучает простой классификатор только на Train-парах."""

    if not scores:
        return ConstantModel(0.0)
    labels = [score.derivation_relation for score in scores]
    if len(set(labels)) < 2:
        return ConstantModel(sum(labels) / len(labels))
    matrix = [feature_vector(score) for score in scores]
    estimator = LogisticRegression(
        random_state=seed,
        solver="liblinear",
        max_iter=1000,
        C=1.0,
    )
    estimator.fit(matrix, labels)
    return LogisticPairModel(estimator)


def evaluate_model(
    scores: Sequence[PairScore],
    model: ConstantModel | LogisticPairModel,
) -> Evaluation:
    return evaluate(scores, predictions=model.predict(scores))


@dataclass(frozen=True)
class Candidate:
    submission: SubmissionView
    score: float | None
    score_jaccard: float | None
    score_tfidf: float | None
    comparison: TokenComparison


@dataclass(frozen=True)
class TopKResult:
    matches: tuple[Candidate, ...]
    same_student: tuple[Candidate, ...]
    skipped_self: int
    skipped_other_assignment: int
    undefined_candidates: int


def top_k(
    target: SubmissionView,
    submissions: Iterable[SubmissionView],
    analyzer: TokenAnalyzer,
    tfidf: TfIdfAnalyzer | None = None,
    *,
    k: int = 5,
) -> TopKResult:
    """Top-k кандидатов того же задания без self-match.

    Повторные версии того же студента не попадают в основной top-k, а
    возвращаются отдельным списком.
    """

    if k < 1:
        raise ValueError("k must be positive")
    matches: list[Candidate] = []
    same_student: list[Candidate] = []
    skipped_self = 0
    skipped_other_assignment = 0
    target_features = analyzer.features(target.code)

    for submission in submissions:
        if submission.submission_id == target.submission_id:
            skipped_self += 1
            continue
        if submission.assignment_id != target.assignment_id:
            skipped_other_assignment += 1
            continue
        other = analyzer.features(submission.code)
        comparison = compare_token_features(target_features, other)
        tfidf_score: float | None = None
        if (
            tfidf is not None
            and tfidf.fitted
            and target_features.error is None
            and other.error is None
        ):
            tfidf_score = tfidf.similarity(
                target_features.tfidf_tokens, other.tfidf_tokens
            )
        candidate = Candidate(
            submission=submission,
            score=comparison.score,
            score_jaccard=comparison.score,
            score_tfidf=tfidf_score,
            comparison=comparison,
        )
        if submission.student_id == target.student_id:
            same_student.append(candidate)
        else:
            matches.append(candidate)

    def sort_key(candidate: Candidate) -> tuple[float, str]:
        return (
            -(candidate.score if candidate.score is not None else -1.0),
            candidate.submission.submission_id,
        )

    matches.sort(key=sort_key)
    same_student.sort(key=sort_key)
    return TopKResult(
        matches=tuple(matches[:k]),
        same_student=tuple(same_student),
        skipped_self=skipped_self,
        skipped_other_assignment=skipped_other_assignment,
        undefined_candidates=sum(1 for item in matches if item.score is None),
    )
