"""Laboratory work 1: submission intake and extensible analyzers."""

from .assignments import Assignment, AssignmentCatalog, AssignmentsDocument
from .config import AnalysisMode, BaselineModel, BaselineResult, PipelineConfig
from .corpus import CorpusBuilder, CorpusRecord
from .exceptions import (
    AnalyzerContractError,
    AnalyzerExecutionError,
    AnalyzerNotFoundError,
    AssignmentNotFoundError,
    SubmissionConflictError,
    SubmissionFormatError,
    SubmissionSchemaError,
)
from .importing import ImportLineError, ImportReport, ImportedRecord, JsonlImporter
from .intake import IntakeResult, SubmissionIntakeService
from .manifest import CorpusManifest, ManifestEntry, build_manifest
from .models import AIDeclaration, Submission, SubmissionContent
from .parser import SubmissionParser
from .repository import InMemorySubmissionRepository, SubmissionRepository
from .sources import InMemorySubmissionSource, JSONLSubmissionSource, SubmissionSource

__all__ = [
    "AIDeclaration",
    "AnalysisMode",
    "AnalyzerContractError",
    "AnalyzerExecutionError",
    "AnalyzerNotFoundError",
    "Assignment",
    "AssignmentCatalog",
    "AssignmentNotFoundError",
    "AssignmentsDocument",
    "BaselineModel",
    "BaselineResult",
    "CorpusBuilder",
    "CorpusManifest",
    "CorpusRecord",
    "ImportLineError",
    "ImportReport",
    "ImportedRecord",
    "InMemorySubmissionRepository",
    "InMemorySubmissionSource",
    "IntakeResult",
    "JSONLSubmissionSource",
    "JsonlImporter",
    "ManifestEntry",
    "PipelineConfig",
    "Submission",
    "SubmissionConflictError",
    "SubmissionContent",
    "SubmissionFormatError",
    "SubmissionIntakeService",
    "SubmissionParser",
    "SubmissionRepository",
    "SubmissionSchemaError",
    "SubmissionSource",
    "build_manifest",
]
