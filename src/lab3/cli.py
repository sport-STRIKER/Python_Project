"""CLI ЛР3: submit, analyze, status, report, cancel."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .errors import Lab3Error, SubmissionNotFoundError
from .runtime import Lab3Settings, build_runtime


def _print(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def _settings_from_args(args: argparse.Namespace) -> Lab3Settings:
    base = Lab3Settings.from_env()
    updates: dict[str, Any] = {}
    if getattr(args, "db", None) is not None:
        updates["db_path"] = args.db
    if getattr(args, "concurrency", None) is not None:
        updates["concurrency_limit"] = args.concurrency
    if getattr(args, "queue_limit", None) is not None:
        updates["queue_limit"] = args.queue_limit
    if getattr(args, "timeout", None) is not None:
        updates["default_timeout_s"] = args.timeout
    return replace(base, **updates)


def _read_payload(args: argparse.Namespace) -> dict[str, Any]:
    if args.file is not None:
        return json.loads(Path(args.file).read_text(encoding="utf-8"))
    if args.payload is not None:
        return json.loads(args.payload)
    raise ValueError("either --file or --payload is required")


def _payload_with_defaults(
    payload: dict[str, Any], student_id: str
) -> dict[str, Any]:
    result = dict(payload)
    result.setdefault("student_id", student_id)
    result.setdefault(
        "submitted_at", datetime.now(timezone.utc).isoformat()
    )
    return result


def _common_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--queue-limit", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=None)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lab3",
        description="Bounded analysis jobs with SQLite history (Lab 3).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    submit = subparsers.add_parser("submit", help="save a submission")
    submit.add_argument("--file", type=Path, default=None)
    submit.add_argument("--payload", default=None)
    submit.add_argument("--student-id", default="cli-student")
    _common_parser(submit)

    analyze = subparsers.add_parser(
        "analyze", help="enqueue analysis and wait for completion"
    )
    analyze.add_argument("--submission-id", required=True)
    analyze.add_argument("--analyzer", default="model-stub")
    analyze.add_argument("--idempotency-key", default=None)
    analyze.add_argument("--job-timeout", type=float, default=None)
    _common_parser(analyze)

    status = subparsers.add_parser("status", help="show a job")
    status.add_argument("--job-id", required=True)
    _common_parser(status)

    report = subparsers.add_parser("report", help="show saved reports")
    report.add_argument("--submission-id", required=True)
    _common_parser(report)

    cancel = subparsers.add_parser("cancel", help="cancel a queued/running job")
    cancel.add_argument("--job-id", required=True)
    _common_parser(cancel)

    jobs = subparsers.add_parser("jobs", help="list jobs for a submission")
    jobs.add_argument("--submission-id", default=None)
    _common_parser(jobs)

    benchmark = subparsers.add_parser(
        "benchmark", help="measure sequential and concurrent throughput"
    )
    benchmark.add_argument("--jobs", type=int, default=20)
    benchmark.add_argument("--delay", type=float, default=0.05)
    benchmark.add_argument("--output", type=Path, default=None)
    benchmark.add_argument("--repeats", type=int, default=3)
    return parser


async def _run_submit(args: argparse.Namespace) -> int:
    runtime = build_runtime(_settings_from_args(args))
    try:
        payload = _payload_with_defaults(_read_payload(args), args.student_id)
        submission, content_hash, created = runtime.service.submit_submission(
            payload
        )
        _print(
            {
                "submission_id": submission.submission_id,
                "assignment_id": submission.assignment_id,
                "student_id": submission.student_id,
                "content_hash": content_hash,
                "created": created,
            }
        )
        return 0
    finally:
        runtime.store.close()


async def _run_analyze(args: argparse.Namespace) -> int:
    runtime = build_runtime(_settings_from_args(args))
    try:
        await runtime.start(recover=True)
        result = await runtime.service.submit_analysis(
            args.submission_id,
            args.analyzer,
            idempotency_key=args.idempotency_key,
            timeout_s=args.job_timeout,
        )
        job = await runtime.service.wait_finished(result.job.job_id)
        _print(
            {
                "created": result.created,
                "job": job.as_dict(),
                "report": (
                    runtime.store.get_report(job.job_id).model_dump(mode="json")
                    if runtime.store.get_report(job.job_id) is not None
                    else None
                ),
            }
        )
        return 0 if job.status.value == "succeeded" else 1
    finally:
        await runtime.close()


async def _run_status(args: argparse.Namespace) -> int:
    runtime = build_runtime(_settings_from_args(args))
    try:
        job = runtime.store.get_job(args.job_id)
        if job is None:
            _print({"error": "job_not_found", "job_id": args.job_id})
            return 2
        _print({"job": job.as_dict()})
        return 0
    finally:
        runtime.store.close()


async def _run_report(args: argparse.Namespace) -> int:
    runtime = build_runtime(_settings_from_args(args))
    try:
        if runtime.store.get_submission(args.submission_id) is None:
            _print(
                {
                    "error": "submission_not_found",
                    "submission_id": args.submission_id,
                }
            )
            return 2
        reports = runtime.store.list_reports(args.submission_id)
        jobs = runtime.store.list_jobs(args.submission_id)
        _print(
            {
                "submission_id": args.submission_id,
                "reports": [item.model_dump(mode="json") for item in reports],
                "jobs": [job.as_dict() for job in jobs],
            }
        )
        return 0
    finally:
        runtime.store.close()


async def _run_cancel(args: argparse.Namespace) -> int:
    runtime = build_runtime(_settings_from_args(args))
    try:
        job = await runtime.service.cancel_job(args.job_id)
        _print({"job": job.as_dict()})
        return 0
    except Lab3Error as exc:
        _print(exc.to_dict())
        return 2
    finally:
        runtime.store.close()


async def _run_jobs(args: argparse.Namespace) -> int:
    runtime = build_runtime(_settings_from_args(args))
    try:
        jobs = runtime.store.list_jobs(args.submission_id)
        _print({"jobs": [job.as_dict() for job in jobs]})
        return 0
    finally:
        runtime.store.close()


def _run_benchmark(args: argparse.Namespace) -> int:
    from .measurements import run_benchmark, write_benchmark

    report = run_benchmark(
        jobs=args.jobs, delay_s=args.delay, repeats=args.repeats
    )
    if args.output is not None:
        write_benchmark(report, args.output)
    _print(report.as_dict())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "submit":
            return asyncio.run(_run_submit(args))
        if args.command == "analyze":
            return asyncio.run(_run_analyze(args))
        if args.command == "status":
            return asyncio.run(_run_status(args))
        if args.command == "report":
            return asyncio.run(_run_report(args))
        if args.command == "cancel":
            return asyncio.run(_run_cancel(args))
        if args.command == "jobs":
            return asyncio.run(_run_jobs(args))
        if args.command == "benchmark":
            return _run_benchmark(args)
    except FileNotFoundError as exc:
        print(f"error: file not found: {exc.filename}", file=sys.stderr)
        return 2
    except (Lab3Error, SubmissionNotFoundError) as exc:
        print(json.dumps(exc.to_dict(), ensure_ascii=False), file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
