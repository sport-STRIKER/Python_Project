"""Учебный auth-адаптер: непрозрачные токены -> principal."""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from lab1.models import Submission

from .errors import AccessDeniedError, AuthenticationError

Role = Literal["student", "teacher"]


@dataclass(frozen=True)
class Principal:
    """Проверенный субъект запроса. Токен здесь не хранится."""

    role: Role
    subject_id: str
    assignment_id: str | None = None

    @property
    def student_id(self) -> str | None:
        return self.subject_id if self.role == "student" else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "subject_id": self.subject_id,
            "assignment_id": self.assignment_id,
        }


class StaticTokenAuth:
    """Фиксированные токены из локальной конфигурации.

    Это не управление аккаунтами и не production-auth: токены нужны только
    для демонстрации разграничения доступа.
    """

    def __init__(self, tokens: dict[str, Principal]) -> None:
        if not tokens:
            raise ValueError("at least one token must be configured")
        self._tokens = dict(tokens)

    @classmethod
    def from_file(cls, path: str | Path) -> "StaticTokenAuth":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tokens: dict[str, Principal] = {}
        for token, value in payload.get("tokens", {}).items():
            role = value.get("role")
            if role not in ("student", "teacher"):
                raise ValueError(f"invalid role for token: {role!r}")
            subject_id = value.get("subject_id")
            if not isinstance(subject_id, str) or not subject_id.strip():
                raise ValueError("subject_id must not be blank")
            assignment_id = value.get("assignment_id")
            if role == "teacher" and not assignment_id:
                raise ValueError("teacher token requires assignment_id")
            tokens[token] = Principal(
                role=role,
                subject_id=subject_id,
                assignment_id=assignment_id,
            )
        return cls(tokens)

    @classmethod
    def from_mapping(
        cls, tokens: dict[str, dict[str, Any]]
    ) -> "StaticTokenAuth":
        principals = {
            token: Principal(
                role=value["role"],
                subject_id=value["subject_id"],
                assignment_id=value.get("assignment_id"),
            )
            for token, value in tokens.items()
        }
        return cls(principals)

    def authenticate(self, token: str) -> Principal:
        for candidate, principal in self._tokens.items():
            if secrets.compare_digest(candidate, token):
                return principal
        raise AuthenticationError("invalid or missing token", field="authorization")

    def authenticate_header(self, header: str | None) -> Principal:
        if not header:
            raise AuthenticationError(
                "authorization header is required", field="authorization"
            )
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise AuthenticationError(
                "expected Authorization: Bearer <token>",
                field="authorization",
            )
        return self.authenticate(token.strip())

    def __len__(self) -> int:
        return len(self._tokens)


def authorize_submission(principal: Principal, submission: Submission) -> None:
    """Student — своя сдача, Teacher — своё задание; иначе 404 на уровне API."""

    if principal.role == "student":
        if submission.student_id == principal.student_id:
            return
    elif principal.role == "teacher":
        if (
            principal.assignment_id is not None
            and submission.assignment_id == principal.assignment_id
        ):
            return
    raise AccessDeniedError("submission is not accessible", field="submission_id")


def submission_payload_for_principal(
    payload: dict[str, Any], principal: Principal
) -> dict[str, Any]:
    """Строит payload сдачи, игнорируя чужой student_id из тела запроса."""

    if principal.role != "student":
        raise AccessDeniedError(
            "only students can create submissions", field="role"
        )
    result = dict(payload)
    result["student_id"] = principal.subject_id
    result.setdefault("submitted_at", datetime.now(timezone.utc).isoformat())
    return result


__all__ = [
    "Principal",
    "Role",
    "StaticTokenAuth",
    "authorize_submission",
    "submission_payload_for_principal",
]
