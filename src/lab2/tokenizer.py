"""Token baseline: 3-граммы, Jaccard и evidence по исходным строкам."""

from __future__ import annotations

import io
import keyword
import tokenize
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

TokenTrigram = tuple[str, str, str]

SERVICE_TOKEN_TYPES = frozenset(
    {
        tokenize.ENCODING,
        tokenize.ENDMARKER,
        tokenize.NEWLINE,
        tokenize.NL,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.COMMENT,
    }
)
KEYWORDS = frozenset(keyword.kwlist)


@dataclass(frozen=True)
class EvidenceRange:
    """Диапазон строк исходного кода (нумерация с 1)."""

    source: str
    line_start: int
    line_end: int

    def __post_init__(self) -> None:
        if self.line_start < 1 or self.line_end < self.line_start:
            raise ValueError("invalid evidence line range")

    def as_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "line_start": self.line_start,
            "line_end": self.line_end,
        }


@dataclass(frozen=True)
class TokenFeatures:
    """Нормализованные токены и производные признаки одной сдачи."""

    tokens: tuple[str, ...]
    tfidf_tokens: tuple[str, ...]
    trigrams: frozenset[TokenTrigram]
    trigram_lines: Mapping[TokenTrigram, tuple[tuple[int, int], ...]]
    template_lines: tuple[int, ...]
    error: str | None
    line_count: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "trigram_lines",
            MappingProxyType(
                {key: tuple(value) for key, value in self.trigram_lines.items()}
            ),
        )


@dataclass(frozen=True)
class TokenComparison:
    score: float | None
    evidence_1: tuple[EvidenceRange, ...]
    evidence_2: tuple[EvidenceRange, ...]
    template_lines_1: tuple[int, ...]
    template_lines_2: tuple[int, ...]
    matches_template: bool
    shared_trigrams: int
    union_trigrams: int
    error_1: str | None
    error_2: str | None
    undefined_reason: str | None

    @property
    def undefined(self) -> bool:
        return self.score is None


def _template_line_numbers(
    lines: Sequence[str], allowed_templates: Iterable[str]
) -> tuple[int, ...]:
    template_set = {template.strip() for template in allowed_templates if template.strip()}
    return tuple(
        line_number
        for line_number, line in enumerate(lines, start=1)
        if line.strip() in template_set
    )


def _normalize_token(token: tokenize.TokenInfo) -> str:
    if token.type == tokenize.NAME:
        if token.string in KEYWORDS:
            return f"KW:{token.string}"
        return "NAME"
    if token.type == tokenize.NUMBER:
        return "NUMBER"
    if token.type == tokenize.STRING:
        return "STRING"
    if token.type == tokenize.OP:
        return f"OP:{token.string}"
    return f"T:{token.type}"


def _tfidf_token(token: tokenize.TokenInfo) -> str:
    """Токен для TF-IDF: сохраняет идентификаторы и литералы.

    Jaccard использует нормализованные ``NAME``/``NUMBER``, а TF-IDF должен
    различать независимые решения, поэтому здесь остаются реальные имена,
    числа и строки.
    """

    if token.type == tokenize.NAME:
        if token.string in KEYWORDS:
            return f"KW:{token.string}"
        return f"ID:{token.string}"
    if token.type == tokenize.NUMBER:
        return f"NUM:{token.string}"
    if token.type == tokenize.STRING:
        return f"STR:{token.string}"
    if token.type == tokenize.OP:
        return f"OP:{token.string}"
    return f"T:{token.type}:{token.string}"


def tokenize_code(
    code: str, allowed_templates: Iterable[str] = ()
) -> TokenFeatures:
    """Строит token features, исключая комментарии, служебные токены и шаблон.

    Идентификаторы нормализуются в ``NAME``, поэтому переименование
    переменных не меняет token baseline. Строки разрешённого шаблона
    исключаются из 3-грамм и отдельно перечисляются в ``template_lines``.
    """

    lines = code.splitlines()
    template_lines = _template_line_numbers(lines, allowed_templates)
    template_line_set = set(template_lines)

    if not code.strip():
        return TokenFeatures(
            tokens=(),
            tfidf_tokens=(),
            trigrams=frozenset(),
            trigram_lines={},
            template_lines=template_lines,
            error=None,
            line_count=len(lines),
        )

    try:
        raw_tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
        return TokenFeatures(
            tokens=(),
            tfidf_tokens=(),
            trigrams=frozenset(),
            trigram_lines={},
            template_lines=template_lines,
            error=f"{type(exc).__name__}: {exc}",
            line_count=len(lines),
        )

    normalized: list[tuple[str, int, int]] = []
    tfidf_values: list[str] = []
    invalid_token = False
    for token in raw_tokens:
        if token.type in SERVICE_TOKEN_TYPES:
            continue
        if token.start[0] in template_line_set:
            continue
        if token.type == tokenize.ERRORTOKEN:
            if token.string.strip():
                invalid_token = True
            continue
        value = _normalize_token(token)
        normalized.append((value, token.start[0], token.end[0]))
        tfidf_values.append(_tfidf_token(token))

    if invalid_token:
        return TokenFeatures(
            tokens=(),
            tfidf_tokens=(),
            trigrams=frozenset(),
            trigram_lines={},
            template_lines=template_lines,
            error="tokenize: invalid token",
            line_count=len(lines),
        )

    tokens = tuple(value for value, _, _ in normalized)
    positions: dict[TokenTrigram, list[tuple[int, int]]] = {}
    for index in range(len(normalized) - 2):
        window = normalized[index : index + 3]
        trigram = (window[0][0], window[1][0], window[2][0])
        start = min(item[1] for item in window)
        end = max(item[2] for item in window)
        positions.setdefault(trigram, []).append((start, end))

    return TokenFeatures(
        tokens=tokens,
        tfidf_tokens=tuple(tfidf_values),
        trigrams=frozenset(positions),
        trigram_lines={key: tuple(value) for key, value in positions.items()},
        template_lines=template_lines,
        error=None,
        line_count=len(lines),
    )


def jaccard(
    left: Iterable[TokenTrigram], right: Iterable[TokenTrigram]
) -> float | None:
    """Jaccard для множеств 3-грамм; ``None`` при пустом объединении."""

    left_set = set(left)
    right_set = set(right)
    union = left_set | right_set
    if not union:
        return None
    return len(left_set & right_set) / len(union)


def _merge_ranges(ranges: Iterable[tuple[int, int]]) -> tuple[EvidenceRange, ...]:
    ordered = sorted(ranges)
    merged: list[tuple[int, int]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(
        EvidenceRange(source="code", line_start=start, line_end=end)
        for start, end in merged
    )


def compare_token_features(
    left: TokenFeatures, right: TokenFeatures
) -> TokenComparison:
    """Сравнивает две сдачи и возвращает score, evidence и причину ``None``."""

    common = left.trigrams & right.trigrams
    union = left.trigrams | right.trigrams

    if left.error or right.error:
        reason = "syntax_error"
    elif not union:
        reason = "empty_token_features"
    else:
        reason = None

    if reason is not None:
        score = None
    else:
        score = len(common) / len(union)

    evidence_1_ranges: list[tuple[int, int]] = []
    evidence_2_ranges: list[tuple[int, int]] = []
    for trigram in common:
        evidence_1_ranges.extend(left.trigram_lines.get(trigram, ()))
        evidence_2_ranges.extend(right.trigram_lines.get(trigram, ()))

    return TokenComparison(
        score=score,
        evidence_1=_merge_ranges(evidence_1_ranges),
        evidence_2=_merge_ranges(evidence_2_ranges),
        template_lines_1=left.template_lines,
        template_lines_2=right.template_lines,
        matches_template=bool(left.template_lines and right.template_lines),
        shared_trigrams=len(common),
        union_trigrams=len(union),
        error_1=left.error,
        error_2=right.error,
        undefined_reason=reason,
    )


class TokenAnalyzer:
    """Token baseline с настраиваемым набором разрешённых строк шаблона."""

    def __init__(self, allowed_templates: Iterable[str] = ()) -> None:
        self._allowed_templates = tuple(allowed_templates)

    @property
    def allowed_templates(self) -> tuple[str, ...]:
        return self._allowed_templates

    def features(self, code: str) -> TokenFeatures:
        return tokenize_code(code, self._allowed_templates)

    def compare(self, code_1: str, code_2: str) -> TokenComparison:
        return compare_token_features(
            self.features(code_1), self.features(code_2)
        )
