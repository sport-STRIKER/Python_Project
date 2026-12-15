"""Release composition root. Lab 3 routes and access checks are retained."""

import logging
import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from lab1.assignments import AssignmentCatalog
from lab3.api import _authorized_submission, _principal, create_app
from lab3.auth import StaticTokenAuth
from lab3.catalog import AnalyzerSpec
from lab3.models import utcnow
from lab3.runtime import Lab3Settings, _build_run_recorder, build_runtime

from .analysis import PROMPT_VERSION, Policy, ReliableAdapter, provider
from .journal import ReleaseStore, TracedExecutor, current_job, log
from .model import MODEL_HASH, PairModel


class DecisionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    outcome: Literal["no_issue", "needs_clarification", "policy_violation"]
    rationale: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def reason(self):
        if self.outcome == "policy_violation" and not self.rationale:
            raise ValueError("policy_violation requires rationale")
        return self


class TeacherDecision(DecisionInput):
    decision_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    report_id: str
    teacher_id: str
    created_at: datetime = Field(default_factory=utcnow)


class Tracking:
    """Keep source snippets out of Lab 3 experiment artifacts."""

    def __init__(self, recorder):
        self.recorder = recorder

    def start_run(self, job_id, params):
        try:
            return self.recorder.start_run(
                job_id, {k: v for k, v in params.items() if k != "submission_id"}
            )
        except Exception:
            log.warning("tracking_start_failed job_id=%s", job_id)
            return None

    def finish_run(self, ref, *, status, report=None, error=None):
        if not ref:
            return
        if report:
            report = {
                k: report[k]
                for k in ("analyzer_id", "analyzer_version", "metadata", "similarity")
            }
        try:
            self.recorder.finish_run(ref, status=status, report=report, error=error)
        except Exception:
            log.warning("tracking_finish_failed")


def release(
    settings,
    auth,
    *,
    policy=Policy(),
    checkpoint=lambda point: None,
    call=None,
    model_name="external",
    model_factory=PairModel,
):
    assignments = AssignmentCatalog.from_file(settings.assignments_path)
    store = ReleaseStore(settings.db_path, checkpoint, assignments)

    def spec(name, model, callback=None):
        return AnalyzerSpec(
            name,
            lambda: ReliableAdapter(
                store, current_job.get(), policy, callback, model_factory=model_factory
            ),
            model_version=model,
            prompt_version=PROMPT_VERSION if name != "pair-ml" else None,
        )

    specs = {
        "model-stub": spec("model-stub", "ast-v1"),
        "pair-ml": spec("pair-ml", MODEL_HASH),
    }
    if call is not None:
        specs["model-external"] = spec("model-external", model_name, call)
    tracking = Tracking(_build_run_recorder(settings))
    runtime = build_runtime(
        settings,
        store=store,
        assignment_catalog=assignments,
        auth=auth,
        adapter_specs=specs,
        executor_factory=TracedExecutor,
        run_recorder=tracking,
    )
    # A different release must not resume a job under a new prompt or model.
    for job in store.list_jobs():
        if job.status.value == "succeeded":
            events = store.history(job.job_id)
            if events and events[-1]["status"] != "ack":
                tracking.finish_run(
                    job.mlflow_run_id,
                    status="succeeded",
                    report=store.get_report(job.job_id).model_dump(mode="json"),
                )
        if not job.status.terminal and (
            job.analyzer_id not in specs
            or runtime.catalog.config_hash(job.analyzer_id) != job.config_hash
        ):
            store.mark_failed(
                job.job_id, "config_changed", "restore original configuration", utcnow()
            )
    app = create_app(runtime)
    app.title = "Lab 4"
    app.version = "1.0.0"

    def teacher(user=Depends(_principal)):
        if user.role != "teacher":
            raise HTTPException(403, "teacher required")
        return user

    def owner(report_id, user):
        row = store.report_owner(report_id)
        if not row:
            raise HTTPException(404, "object not found")
        _authorized_submission(runtime.service, user, row["submission_id"])
        return row

    @app.get("/live")
    async def live():
        return {"alive": True}

    @app.get("/ready")
    async def ready():
        try:
            store._read("SELECT 1 FROM events LIMIT 1")
        except sqlite3.Error:
            raise HTTPException(503, "database unavailable") from None
        if not runtime.executor.started or runtime.executor.stopping:
            raise HTTPException(503, "executor unavailable")
        return {"ready": True}

    @app.get("/summary")
    async def summary(user=Depends(teacher)):
        return store.summary(user.assignment_id)

    @app.get("/jobs/{job_id}/events")
    async def events(job_id: str, user=Depends(teacher)):
        job = runtime.service.get_job(job_id)
        _authorized_submission(runtime.service, user, job.submission_id)
        return store.history(job_id)

    @app.get("/reports/{report_id}")
    async def view(report_id: str, user=Depends(_principal)):
        row = owner(report_id, user)
        sub = store.get_submission(row["submission_id"])
        result = {"report": store.get_report(row["job_id"]), "report_id": report_id}
        if user.role == "teacher":
            result.update(
                ai_declaration=sub.ai_declaration, decisions=store.decisions(report_id)
            )
        else:
            result["feedback"] = [
                dict(outcome=d["outcome"], created_at=d["created_at"])
                for d in store.decisions(report_id)
            ]
        return result

    @app.post("/reports/{report_id}/decisions", status_code=201)
    async def decide(report_id: str, body: DecisionInput, user=Depends(teacher)):
        owner(report_id, user)
        decision = TeacherDecision(
            **body.model_dump(), teacher_id=user.subject_id, report_id=report_id
        )
        store.decide(decision)
        return decision

    return app


def factory():
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = Path(os.getenv("LAB4_STATE", "state"))
    auth = StaticTokenAuth.from_file(os.getenv("LAB4_AUTH", ".lab4-auth.json"))
    uri = os.getenv("MLFLOW_TRACKING_URI")
    settings = Lab3Settings(
        db_path=root / "jobs.db",
        runs_dir=root / "runs",
        concurrency_limit=1,
        assignments_path="data/assignments.json",
        use_mlflow=bool(uri),
        mlflow_tracking_uri=uri,
    )
    url = os.getenv("MODEL_URL")
    model = os.getenv("MODEL_NAME", "")
    call = provider(url, model, os.getenv("MODEL_KEY", "")) if url else None
    return release(
        settings,
        auth,
        policy=Policy(int(os.getenv("MAX_ATTEMPTS", "3"))),
        call=call,
        model_name=model,
    )
