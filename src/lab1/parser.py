"""Разбор JSON и JSONL в доменную модель Submission."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from .exceptions import SubmissionFormatError, SubmissionSchemaError
from .models import Submission


class SubmissionParser:
    """Преобразует JSON-строку или mapping в ``Submission``.

    Парсер не изменяет входной mapping. Синтаксическая ошибка JSON и ошибка
    схемы разделены на разные классы исключений.
    """

    def parse_json(self, payload: str | bytes) -> Submission:
        try:
            raw = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            message = f"invalid JSON: {exc}"
            raise SubmissionFormatError(message, field="$") from exc
        return self.parse_mapping(raw)

    def parse_mapping(self, raw: Mapping[str, Any] | Any) -> Submission:
        if not isinstance(raw, Mapping):
            raise SubmissionSchemaError(
                "submission must be a JSON object", field="$"
            )

        try:
            # dict(raw) создаёт поверхностную копию верхнего уровня. Pydantic
            # не мутирует вход, но копия отделяет парсер от вызывающего кода.
            return Submission.model_validate(dict(raw))
        except ValidationError as exc:
            first = exc.errors()[0]
            field = ".".join(str(part) for part in first["loc"]) or "$"
            raise SubmissionSchemaError(str(first["msg"]), field=field) from exc
