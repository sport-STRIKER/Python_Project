"""Manifest корпуса: идентификаторы, хеши и версия обработки."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictStr

if TYPE_CHECKING:
    from .importing import ImportReport


class ManifestEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    submission_id: StrictStr = Field(min_length=1)
    assignment_id: StrictStr = Field(min_length=1)
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_file: StrictStr = Field(min_length=1)
    line_number: int = Field(ge=1)
    processing_version: StrictStr = Field(min_length=1)


class CorpusManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest_version: StrictStr = Field(default="1.0", min_length=1)
    processing_version: StrictStr = Field(min_length=1)
    source_file: StrictStr = Field(min_length=1)
    created_at: AwareDatetime
    entries: tuple[ManifestEntry, ...] = ()


def build_manifest(
    report: "ImportReport",
    *,
    source_file: str,
    processing_version: str,
    manifest_version: str = "1.0",
    created_at: datetime | None = None,
) -> CorpusManifest:
    """Строит manifest только по уникальным принятым записям."""

    entries = tuple(
        ManifestEntry(
            submission_id=record.submission.submission_id,
            assignment_id=record.submission.assignment_id,
            content_hash=record.content_hash,
            source_file=source_file,
            line_number=record.line_number,
            processing_version=processing_version,
        )
        for record in report.accepted
    )
    return CorpusManifest(
        manifest_version=manifest_version,
        processing_version=processing_version,
        source_file=source_file,
        created_at=created_at or datetime.now(timezone.utc),
        entries=entries,
    )
