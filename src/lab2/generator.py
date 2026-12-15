"""Генератор учебного корпуса ЛР2.

Корпус детерминирован: seed фиксирован, семейства явно делятся на train/test
префиксом ``family_id``. Производные одной работы всегда остаются в одном
семействе.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .corpus import PairRecord, check_no_content_overlap

CORPUS_SEED = 20261204
ASSIGNMENT_ID = "lab2-similarity"
ALLOWED_TEMPLATES = ("def solve(data):", "    return result")
TRAIN_FAMILIES = frozenset(
    {"F01", "F02", "F03", "F04", "F05", "F06", "IND-01", "IND-02", "IND-03", "TPL-01", "TPL-02", "TPL-03"}
)
TEST_FAMILIES = frozenset(
    {"F07", "F08", "F09", "F10", "IND-04", "IND-05", "TPL-04", "TPL-05"}
)


@dataclass(frozen=True)
class GeneratedSubmission:
    submission_id: str
    student_id: str
    code: str
    text: str


BASE_SOLUTIONS: dict[str, tuple[str, str]] = {
    "F01": (
        "Сумма квадратов элементов списка.",
        "def solve(data):\n"
        "    result = []\n"
        "    for item in data:\n"
        "        result.append(item * item + 1)\n"
        "    return result\n",
    ),
    "F02": (
        "Фильтрация чётных чисел.",
        "def solve(data):\n"
        "    result = []\n"
        "    for item in data:\n"
        "        if item % 2 == 0:\n"
        "            result.append(item)\n"
        "    return result\n",
    ),
    "F03": (
        "Приведение строк к верхнему регистру.",
        "def solve(data):\n"
        "    result = []\n"
        "    for item in data:\n"
        "        result.append(str(item).upper())\n"
        "    return result\n",
    ),
    "F04": (
        "Удаление повторов с сохранением порядка.",
        "def solve(data):\n"
        "    result = []\n"
        "    seen = set()\n"
        "    for item in data:\n"
        "        if item not in seen:\n"
        "            seen.add(item)\n"
        "            result.append(item)\n"
        "    return result\n",
    ),
    "F05": (
        "Сортировка и удвоение элементов.",
        "def solve(data):\n"
        "    result = []\n"
        "    for item in sorted(data):\n"
        "        result.append(item * 2)\n"
        "    return result\n",
    ),
    "F06": (
        "Обход списка через while.",
        "def solve(data):\n"
        "    result = []\n"
        "    index = 0\n"
        "    while index < len(data):\n"
        "        result.append(data[index] + 1)\n"
        "        index += 1\n"
        "    return result\n",
    ),
    "F07": (
        "Вложенные диапазоны.",
        "def solve(data):\n"
        "    result = []\n"
        "    for item in data:\n"
        "        for value in range(item):\n"
        "            result.append(value)\n"
        "    return result\n",
    ),
    "F08": (
        "Списочное выражение с фильтром.",
        "def solve(data):\n"
        "    result = []\n"
        "    result = [item - 1 for item in data if item > 0]\n"
        "    return result\n",
    ),
    "F09": (
        "Накопление суммы.",
        "def solve(data):\n"
        "    result = []\n"
        "    total = 0\n"
        "    for item in data:\n"
        "        total = total + item\n"
        "    result.append(total)\n"
        "    return result\n",
    ),
    "F10": (
        "Рекурсивная обработка головы списка.",
        "def solve(data):\n"
        "    result = []\n"
        "    if data:\n"
        "        result.append(data[0] * 3)\n"
        "        result.extend(solve(data[1:]))\n"
        "    return result\n",
    ),
}

RENAMES = {
    "item": "element",
    "seen": "visited",
    "index": "position",
    "value": "entry",
    "total": "accumulator",
}


def formatting_variant(code: str) -> str:
    """Меняет пробелы и пустые строки, не меняя поток токенов."""

    return "\n\n".join(f"{line}  " for line in code.splitlines()) + "\n"


def rename_variant(code: str) -> str:
    """Переименовывает переменные, сохраняя строки разрешённого шаблона."""

    updated = code
    for old, new in RENAMES.items():
        updated = re.sub(rf"\b{re.escape(old)}\b", new, updated)
    return updated


def _family_split(key: str) -> str:
    return "train" if key in TRAIN_FAMILIES else "test"


def _submission(key: str, variant: str, code: str, text: str) -> GeneratedSubmission:
    return GeneratedSubmission(
        submission_id=f"lab2-{key}-{variant}",
        student_id=f"student-{key}-{variant}",
        code=code,
        text=text,
    )


def _pair(
    key: str,
    pair_suffix: str,
    left: GeneratedSubmission,
    right: GeneratedSubmission,
    *,
    derivation_relation: bool,
    template_only: bool,
) -> PairRecord:
    return PairRecord(
        pair_id=f"pair-{key}-{pair_suffix}",
        submission_id_1=left.submission_id,
        submission_id_2=right.submission_id,
        student_id_1=left.student_id,
        student_id_2=right.student_id,
        assignment_id=ASSIGNMENT_ID,
        family_id=f"{_family_split(key)}-{key}",
        derivation_relation=derivation_relation,
        template_only=template_only,
        code_1=left.code,
        code_2=right.code,
        text_1=left.text,
        text_2=right.text,
    )


def _family_pairs() -> list[PairRecord]:
    pairs: list[PairRecord] = []
    for key, (text, code) in BASE_SOLUTIONS.items():
        base = _submission(key, "base", code, text)
        exact = _submission(key, "exact", code, text)
        formatted = _submission(key, "format", formatting_variant(code), text)
        renamed = _submission(key, "rename", rename_variant(code), text)
        pairs.extend(
            [
                _pair(
                    key,
                    "base-exact",
                    base,
                    exact,
                    derivation_relation=True,
                    template_only=False,
                ),
                _pair(
                    key,
                    "base-format",
                    base,
                    formatted,
                    derivation_relation=True,
                    template_only=False,
                ),
                _pair(
                    key,
                    "base-rename",
                    base,
                    renamed,
                    derivation_relation=True,
                    template_only=False,
                ),
                _pair(
                    key,
                    "format-rename",
                    formatted,
                    renamed,
                    derivation_relation=True,
                    template_only=False,
                ),
            ]
        )
    return pairs


TEMPLATE_PAIRS: dict[str, tuple[str, str, str, str]] = {
    "TPL-01": (
        "def solve(data):\n    result = []\n    for item in data:\n        result.append(item + 1)\n    return result\n",
        "def solve(data):\n    result = []\n    for item in data:\n        result.append(item - 1)\n    return result\n",
        "Сложение элементов.",
        "Вычитание элементов.",
    ),
    "TPL-02": (
        "def solve(data):\n    result = []\n    for item in data:\n        result.append(item * 2)\n    return result\n",
        "def solve(data):\n    result = []\n    for item in data:\n        result.append(item / 2)\n    return result\n",
        "Удвоение элементов.",
        "Деление элементов.",
    ),
    "TPL-03": (
        "def solve(data):\n    result = []\n    for item in data:\n        if item > 0:\n            result.append(item)\n    return result\n",
        "def solve(data):\n    result = []\n    for item in data:\n        if item < 0:\n            result.append(item)\n    return result\n",
        "Положительные элементы.",
        "Отрицательные элементы.",
    ),
    "TPL-04": (
        "def solve(data):\n    result = []\n    index = 0\n    while index < len(data):\n        result.append(data[index])\n        index += 1\n    return result\n",
        "def solve(data):\n    result = []\n    for item in reversed(data):\n        result.append(str(item))\n    return result\n",
        "Копирование через while.",
        "Строки в обратном порядке.",
    ),
    "TPL-05": (
        "def solve(data):\n    result = []\n    total = 0\n    for item in data:\n        total = total - item\n    result.append(total * 2)\n    return result\n",
        "def solve(data):\n    result = []\n    for item in data:\n        result.append(bool(item))\n    return result\n",
        "Разность элементов.",
        "Булевы значения.",
    ),
}


def _template_pairs() -> list[PairRecord]:
    pairs: list[PairRecord] = []
    for key, (code_1, code_2, text_1, text_2) in TEMPLATE_PAIRS.items():
        left = _submission(key, "a", code_1, text_1)
        right = _submission(key, "b", code_2, text_2)
        pairs.append(
            _pair(
                key,
                "template",
                left,
                right,
                derivation_relation=False,
                template_only=True,
            )
        )
    return pairs


INDEPENDENT_PAIRS: dict[str, tuple[str, str]] = {
    "IND-01": ("F01", "F03"),
    "IND-02": ("F04", "F06"),
    "IND-03": ("F02", "F05"),
    "IND-04": ("F08", "F10"),
    "IND-05": ("F07", "F09"),
}


def _independent_pairs() -> list[PairRecord]:
    pairs: list[PairRecord] = []
    for key, (left_key, right_key) in INDEPENDENT_PAIRS.items():
        left_text, left_code = BASE_SOLUTIONS[left_key]
        right_text, right_code = BASE_SOLUTIONS[right_key]
        left = _submission(key, "a", left_code, left_text)
        right = _submission(key, "b", right_code, right_text)
        pairs.append(
            _pair(
                key,
                "independent",
                left,
                right,
                derivation_relation=False,
                template_only=False,
            )
        )
    return pairs


def _same_student_pairs() -> list[PairRecord]:
    """Версии одной работы одного студента: сравниваются отдельно."""

    specs = (
        ("F01", formatting_variant),
        ("F07", rename_variant),
        ("F09", formatting_variant),
    )
    pairs: list[PairRecord] = []
    for key, variant in specs:
        text, code = BASE_SOLUTIONS[key]
        first = GeneratedSubmission(
            submission_id=f"lab2-{key}-retake-v1",
            student_id=f"student-{key}-retake",
            code=code,
            text=text,
        )
        second = GeneratedSubmission(
            submission_id=f"lab2-{key}-retake-v2",
            student_id=f"student-{key}-retake",
            code=variant(code),
            text=text,
        )
        pairs.append(
            _pair(
                key,
                "same-student",
                first,
                second,
                derivation_relation=False,
                template_only=False,
            )
        )
    return pairs


def generate_corpus(seed: int = CORPUS_SEED) -> tuple[PairRecord, ...]:
    """Создаёт 53 пары и 66 уникальных сдач (детерминированно)."""

    pairs = (
        _family_pairs()
        + _template_pairs()
        + _independent_pairs()
        + _same_student_pairs()
    )
    random.Random(seed).shuffle(pairs)
    return tuple(pairs)


def write_corpus(path: str | Path, *, seed: int = CORPUS_SEED) -> int:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    records: Iterable[PairRecord] = generate_corpus(seed)
    check_no_content_overlap(records)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for pair in records:
            handle.write(
                json.dumps(pair.model_dump(mode="json"), ensure_ascii=False) + "\n"
            )
            count += 1
    return count


def corpus_summary(path: str | Path) -> dict[str, Any]:
    """Краткая сводка по файлу корпуса без загрузки всего списка."""

    from .corpus import iter_submissions, read_pairs

    pairs = list(read_pairs(path))
    submissions = list(iter_submissions(pairs))
    return {
        "pairs": len(pairs),
        "submissions": len(submissions),
        "families": len({pair.family_id for pair in pairs}),
        "template_only_pairs": sum(1 for pair in pairs if pair.template_only),
        "derivation_pairs": sum(1 for pair in pairs if pair.derivation_relation),
        "same_student_pairs": sum(
            1 for pair in pairs if pair.student_id_1 == pair.student_id_2
        ),
        "train_pairs": sum(1 for pair in pairs if pair.split == "train"),
        "test_pairs": sum(1 for pair in pairs if pair.split == "test"),
    }
