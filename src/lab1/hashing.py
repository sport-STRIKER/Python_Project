"""Детерминированное хеширование сдачи."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .models import Submission


def canonical_json(value: Any) -> str:
    """Сериализует значение в канонический JSON.

    Ключи сортируются, пробелы удаляются, Unicode сохраняется. Одинаковое
    логическое содержимое даёт одинаковую строку и одинаковый SHA-256.
    """

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def compute_submission_hash(submission: Submission) -> str:
    """Хеш валидированной сдачи.

    Хешируется нормализованное представление Pydantic, а не исходная строка.
    Поэтому порядок ключей и форматирование JSON не влияют на результат.
    """

    return sha256_text(canonical_json(submission.to_domain_dict()))
