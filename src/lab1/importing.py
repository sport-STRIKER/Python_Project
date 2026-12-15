"""Импорт JSONL-файла с отчётом по каждой строке."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .corpus import CorpusBuilder, CorpusRecord
from .exceptions import SubmissionError, SubmissionFormatError
from .intake import SubmissionIntakeService
from .models import Submission


@dataclass(frozen=True)
class ImportedRecord:
    line_number: int
    submission: Submission
    content_hash: str
    status: Literal["accepted", "duplicate"]


@dataclass(frozen=True)
class ImportLineError:
    line_number: int
    code: str
    field: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": self.line_number,
            "code": self.code,
            "field": self.field,
            "message": self.message,
        }


@dataclass(frozen=True)
class ImportReport:
    accepted: tuple[ImportedRecord, ...]
    duplicate: tuple[ImportedRecord, ...]
    errors: tuple[ImportLineError, ...]

    @property
    def total(self) -> int:
        return len(self.accepted) + len(self.duplicate) + len(self.errors)

    def to_dict(self) -> dict[str, Any]:
        def record_to_dict(record: ImportedRecord) -> dict[str, Any]:
            return {
                "submission_id": record.submission.submission_id,
                "assignment_id": record.submission.assignment_id,
                "content_hash": record.content_hash,
                "line": record.line_number,
            }

        return {
            "accepted": [record_to_dict(item) for item in self.accepted],
            "duplicate": [record_to_dict(item) for item in self.duplicate],
            "errors": [item.to_dict() for item in self.errors],
        }


def build_corpus(
    report: ImportReport, processing_version: str = "lab1-v1"
) -> tuple[CorpusRecord, ...]:
    """Строит записи корпуса только из уникальных принятых сдач."""

    builder = CorpusBuilder(processing_version=processing_version)
    return tuple(builder.build(record.submission) for record in report.accepted)


class JsonlImporter:
    """Читает JSONL построчно.

    Повреждённая строка не прерывает импорт: она попадает в ``errors`` с
    номером строки. Файл закрывается контекстным менеджером.
    """

    def __init__(
        self,
        service: SubmissionIntakeService,
        *,
        processing_version: str = "lab1-v1",
    ) -> None:
        self._service = service
        self._processing_version = processing_version

    @property
    def processing_version(self) -> str:
        return self._processing_version

    def import_file(self, path: str | Path) -> ImportReport:
        accepted: list[ImportedRecord] = []
        duplicate: list[ImportedRecord] = []
        errors: list[ImportLineError] = []

        with Path(path).open("rb") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                if not raw_line.strip():
                    continue
                try:
                    result = self._service.submit_json(raw_line.decode("utf-8"))
                except UnicodeDecodeError as exc:
                    errors.append(
                        ImportLineError(
                            line_number=line_number,
                            code=SubmissionFormatError.code,
                            field="$",
                            message=f"invalid UTF-8: {exc}",
                        )
                    )
                    continue
                except SubmissionError as exc:
                    errors.append(
                        ImportLineError(
                            line_number=line_number,
                            code=exc.code,
                            field=exc.field,
                            message=exc.message,
                        )
                    )
                    continue

                record = ImportedRecord(
                    line_number=line_number,
                    submission=result.submission,
                    content_hash=result.content_hash,
                    status=result.status,
                )
                if result.status == "accepted":
                    accepted.append(record)
                else:
                    duplicate.append(record)

        return ImportReport(
            accepted=tuple(accepted),
            duplicate=tuple(duplicate),
            errors=tuple(errors),
        )
