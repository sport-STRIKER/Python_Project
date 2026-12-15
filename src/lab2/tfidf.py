"""TF-IDF и косинусное сходство; fit только на Train.

Реализация потоковая: словарь строится по одному документу, полные тексты
Train не удерживаются в памяти. Хранятся только document frequency n-грамм и
IDF, то есть O(V), где V — число встреченных n-грамм.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence

from .corpus import SubmissionView
from .tokenizer import TokenAnalyzer

NGRAM_RANGE = (1, 3)


def _ngrams(
    tokens: Sequence[str], ngram_range: tuple[int, int] = NGRAM_RANGE
) -> Iterable[tuple[str, ...]]:
    for size in range(ngram_range[0], ngram_range[1] + 1):
        for index in range(len(tokens) - size + 1):
            yield tuple(tokens[index : index + size])


class TfIdfAnalyzer:
    """Потоковый TF-IDF с косинусным сходством.

    ``fit`` вызывается только на Train-сдачах и не собирает список текстов:
    он обновляет document frequency по одному документу. ``transform`` строит
    разреженный вектор только для текущей пары. Память: O(V) на словарь и IDF,
    O(nnz) на вектор одной пары.
    """

    def __init__(
        self,
        *,
        ngram_range: tuple[int, int] = NGRAM_RANGE,
    ) -> None:
        if ngram_range[0] < 1 or ngram_range[1] < ngram_range[0]:
            raise ValueError("invalid ngram_range")
        self._ngram_range = ngram_range
        self._document_frequency: Counter[tuple[str, ...]] = Counter()
        self._idf: dict[tuple[str, ...], float] = {}
        self._fitted = False
        self._document_count = 0

    @property
    def fitted(self) -> bool:
        return self._fitted

    @property
    def document_count(self) -> int:
        return self._document_count

    @property
    def vocabulary_size(self) -> int:
        return len(self._idf)

    @property
    def ngram_range(self) -> tuple[int, int]:
        return self._ngram_range

    def fit(self, documents: Iterable[Sequence[str]]) -> "TfIdfAnalyzer":
        document_frequency: Counter[tuple[str, ...]] = Counter()
        document_count = 0
        for tokens in documents:
            if not tokens:
                continue
            document_count += 1
            document_frequency.update(
                set(_ngrams(tokens, self._ngram_range))
            )
        self._document_frequency = document_frequency
        self._document_count = document_count
        self._idf = {
            term: math.log((1 + document_count) / (1 + frequency)) + 1.0
            for term, frequency in document_frequency.items()
        }
        self._fitted = True
        return self

    def fit_submissions(
        self,
        submissions: Iterable[SubmissionView],
        analyzer: TokenAnalyzer,
    ) -> "TfIdfAnalyzer":
        return self.fit(
            analyzer.features(item.code).tfidf_tokens for item in submissions
        )

    def transform(self, tokens: Sequence[str]) -> dict[tuple[str, ...], float] | None:
        if not self._fitted:
            raise RuntimeError("TfIdfAnalyzer.fit must be called before transform")
        if not tokens:
            return None
        counts = Counter(_ngrams(tokens, self._ngram_range))
        if not counts:
            return None
        total = sum(counts.values())
        vector: dict[tuple[str, ...], float] = {}
        for term, count in counts.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            tf = count / total
            vector[term] = (1.0 + math.log(tf)) * idf
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm == 0.0:
            return None
        return {term: value / norm for term, value in vector.items()}

    def similarity(
        self, tokens_1: Sequence[str], tokens_2: Sequence[str]
    ) -> float | None:
        if not self._fitted:
            raise RuntimeError("TfIdfAnalyzer.fit must be called before similarity")
        vector_1 = self.transform(tokens_1)
        vector_2 = self.transform(tokens_2)
        if vector_1 is None or vector_2 is None:
            return None
        if len(vector_1) > len(vector_2):
            vector_1, vector_2 = vector_2, vector_1
        value = sum(
            weight * vector_2.get(term, 0.0)
            for term, weight in vector_1.items()
        )
        return max(0.0, min(1.0, value))
