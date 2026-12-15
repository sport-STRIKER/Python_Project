"""CLI импорта JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .corpus import CorpusRecord
from .importing import JsonlImporter, build_corpus
from .intake import SubmissionIntakeService
from .manifest import build_manifest
from .repository import InMemorySubmissionRepository


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lab1",
        description="Submission intake and extensible analyzers (Lab 1).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    import_parser = subparsers.add_parser(
        "import",
        help="import a JSONL file and print an acceptance report",
    )
    import_parser.add_argument("file", type=Path, help="path to a JSONL file")
    import_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="write a corpus manifest JSON to this path",
    )
    import_parser.add_argument(
        "--processing-version",
        default="lab1-v1",
        help="processing version recorded in the manifest",
    )
    import_parser.add_argument(
        "--manifest-version",
        default="1.0",
        help="manifest schema version",
    )
    import_parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="write accepted submissions as a corpus JSONL to this path",
    )
    return parser


def _corpus_record_to_dict(record: CorpusRecord) -> dict[str, Any]:
    declaration = record.ai_declaration
    return {
        "submission_id": record.submission_id,
        "assignment_id": record.assignment_id,
        "student_id": record.student_id,
        "submitted_at": record.submitted_at.isoformat(),
        "text": record.text,
        "code": record.code,
        "features": dict(record.features),
        "ai_declaration": (
            declaration.model_dump(mode="json") if declaration is not None else None
        ),
        "label": record.label,
        "processing_version": record.processing_version,
    }


def run_import(args: argparse.Namespace) -> int:
    repository = InMemorySubmissionRepository()
    service = SubmissionIntakeService(repository)
    importer = JsonlImporter(
        service, processing_version=args.processing_version
    )
    report = importer.import_file(args.file)

    if args.manifest is not None:
        manifest = build_manifest(
            report,
            source_file=str(args.file),
            processing_version=args.processing_version,
            manifest_version=args.manifest_version,
        )
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            manifest.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

    if args.corpus is not None:
        records = build_corpus(report, args.processing_version)
        args.corpus.parent.mkdir(parents=True, exist_ok=True)
        args.corpus.write_text(
            "".join(
                json.dumps(_corpus_record_to_dict(record), ensure_ascii=False) + "\n"
                for record in records
            ),
            encoding="utf-8",
        )

    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "import":
        try:
            return run_import(args)
        except FileNotFoundError as exc:
            print(f"error: file not found: {exc.filename}", file=sys.stderr)
            return 2
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    parser.error(f"unknown command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
