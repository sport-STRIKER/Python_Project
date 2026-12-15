"""FastAPI-интерфейс ЛР3."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from lab1.exceptions import SubmissionError
from lab1.models import Submission

from .auth import (
    Principal,
    StaticTokenAuth,
    authorize_submission,
    submission_payload_for_principal,
)
from .errors import (
    AccessDeniedError,
    AuthenticationError,
    Lab3Error,
    SubmissionNotFoundError,
)
from .runtime import Lab3Runtime, Lab3Settings, build_runtime
from .service import AnalysisJobService


class SubmissionIn(BaseModel):
    submission_id: str = Field(min_length=1)
    assignment_id: str = Field(min_length=1)
    student_id: str | None = None
    submitted_at: str | None = None
    content: dict[str, Any]
    ai_declaration: dict[str, Any]


class AnalysisIn(BaseModel):
    analyzer_id: str = "model-stub"
    idempotency_key: str | None = None
    timeout_s: float | None = Field(default=None, gt=0)


def _runtime(request: Request) -> Lab3Runtime:
    return request.app.state.runtime


def _service(request: Request) -> AnalysisJobService:
    return _runtime(request).service


def _auth(request: Request) -> StaticTokenAuth:
    return _runtime(request).auth


def _principal(
    request: Request,
    authorization: str | None = Header(default=None),
) -> Principal:
    return _auth(request).authenticate_header(authorization)


def _job_payload(job) -> dict[str, Any]:
    return job.as_dict()


def _submission_or_404(
    service: AnalysisJobService, submission_id: str
) -> Submission:
    submission = service.store.get_submission(submission_id)
    if submission is None:
        raise SubmissionNotFoundError(
            "submission not found", field="submission_id"
        )
    return submission


def _authorized_submission(
    service: AnalysisJobService, principal: Principal, submission_id: str
) -> Submission:
    submission = _submission_or_404(service, submission_id)
    authorize_submission(principal, submission)
    return submission


def _lab_error_handler(request: Request, exc: Lab3Error) -> JSONResponse:
    del request
    if isinstance(exc, AccessDeniedError):
        # Не раскрываем существование чужого объекта.
        return JSONResponse(
            status_code=404,
            content={"code": "not_found", "message": "object not found"},
        )
    headers = {}
    if isinstance(exc, AuthenticationError):
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse(
        status_code=exc.http_status,
        content={"code": exc.code, "message": exc.message, "field": exc.field},
        headers=headers,
    )


def _submission_error_handler(
    request: Request, exc: SubmissionError
) -> JSONResponse:
    del request
    status_code = 409 if exc.code == "submission_conflict" else 400
    return JSONResponse(
        status_code=status_code,
        content={"code": exc.code, "message": exc.message, "field": exc.field},
    )


def create_app(
    runtime: Lab3Runtime | None = None,
    *,
    settings: Lab3Settings | None = None,
    start_on_lifespan: bool = True,
) -> FastAPI:
    runtime = runtime or build_runtime(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_on_lifespan:
            await app.state.runtime.start(recover=True)
        try:
            yield
        finally:
            if start_on_lifespan:
                await app.state.runtime.close()

    app = FastAPI(
        title="Lab 3 submission analysis",
        version="0.3.0",
        lifespan=lifespan,
    )
    app.state.runtime = runtime
    app.add_exception_handler(Lab3Error, _lab_error_handler)
    app.add_exception_handler(SubmissionError, _submission_error_handler)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "concurrency_limit": runtime.executor.concurrency_limit,
            "queue_limit": runtime.executor.queue_limit,
        }

    @app.post("/submissions", status_code=status.HTTP_201_CREATED)
    async def create_submission(
        payload: SubmissionIn,
        principal: Principal = Depends(_principal),
        service: AnalysisJobService = Depends(_service),
    ) -> dict[str, Any]:
        body = submission_payload_for_principal(
            payload.model_dump(exclude_none=True), principal
        )
        submission, content_hash, created = service.submit_submission(body)
        return {
            "submission_id": submission.submission_id,
            "assignment_id": submission.assignment_id,
            "student_id": submission.student_id,
            "content_hash": content_hash,
            "created": created,
        }

    @app.post(
        "/submissions/{submission_id}/analysis",
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def submit_analysis(
        submission_id: str,
        payload: AnalysisIn,
        principal: Principal = Depends(_principal),
        service: AnalysisJobService = Depends(_service),
    ) -> dict[str, Any]:
        _authorized_submission(service, principal, submission_id)
        result = await service.submit_analysis(
            submission_id,
            payload.analyzer_id,
            idempotency_key=payload.idempotency_key,
            timeout_s=payload.timeout_s,
        )
        return {
            "created": result.created,
            "job": _job_payload(result.job),
        }

    @app.get("/jobs/{job_id}")
    async def get_job(
        job_id: str,
        principal: Principal = Depends(_principal),
        service: AnalysisJobService = Depends(_service),
    ) -> dict[str, Any]:
        job = service.store.get_job(job_id)
        if job is None:
            raise AccessDeniedError("job is not accessible", field="job_id")
        submission = _submission_or_404(service, job.submission_id)
        authorize_submission(principal, submission)
        return {"job": _job_payload(job)}

    @app.get("/submissions/{submission_id}/reports")
    async def get_reports(
        submission_id: str,
        principal: Principal = Depends(_principal),
        service: AnalysisJobService = Depends(_service),
    ) -> dict[str, Any]:
        _authorized_submission(service, principal, submission_id)
        reports = service.get_reports(submission_id)
        jobs = service.store.list_jobs(submission_id)
        return {
            "submission_id": submission_id,
            "reports": [
                report.model_dump(mode="json") for report in reports
            ],
            "jobs": [_job_payload(job) for job in jobs],
        }

    @app.post("/jobs/{job_id}/cancel")
    async def cancel_job(
        job_id: str,
        principal: Principal = Depends(_principal),
        service: AnalysisJobService = Depends(_service),
    ) -> dict[str, Any]:
        job = service.store.get_job(job_id)
        if job is None:
            raise AccessDeniedError("job is not accessible", field="job_id")
        submission = _submission_or_404(service, job.submission_id)
        authorize_submission(principal, submission)
        cancelled = await service.cancel_job(job_id)
        return {"job": _job_payload(cancelled)}

    return app


__all__ = ["AnalysisIn", "SubmissionIn", "create_app"]
