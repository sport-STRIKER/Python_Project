from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from lab3.adapters import ControllableTestAdapter
from lab3.api import create_app
from lab3.auth import StaticTokenAuth
from lab3.catalog import AnalyzerSpec
from lab3.models import JobStatus
from lab3.runs import NoopRunRecorder
from lab3.runtime import Lab3Settings, build_runtime

from lab3_helpers import make_assignments

ROOT = Path(__file__).resolve().parents[1]
STUDENT = {"Authorization": "Bearer student-token"}
OTHER_STUDENT = {"Authorization": "Bearer other-student-token"}
TEACHER = {"Authorization": "Bearer teacher-token"}
OTHER_TEACHER = {"Authorization": "Bearer other-teacher-token"}


def _auth() -> StaticTokenAuth:
    return StaticTokenAuth.from_mapping(
        {
            "student-token": {"role": "student", "subject_id": "student-1"},
            "other-student-token": {
                "role": "student",
                "subject_id": "student-2",
            },
            "teacher-token": {
                "role": "teacher",
                "subject_id": "teacher-1",
                "assignment_id": "lab1-python-core",
            },
            "other-teacher-token": {
                "role": "teacher",
                "subject_id": "teacher-2",
                "assignment_id": "lab2-similarity",
            },
        }
    )


def _settings(tmp_path: Path, *, concurrency: int = 2, queue: int = 5) -> Lab3Settings:
    return Lab3Settings(
        db_path=tmp_path / "api.db",
        assignments_path=ROOT / "data" / "assignments.json",
        auth_path=ROOT / "data" / "auth.json",
        runs_dir=tmp_path / "runs",
        concurrency_limit=concurrency,
        queue_limit=queue,
        default_timeout_s=10.0,
    )


def _submission_body(
    submission_id: str, assignment_id: str = "lab1-python-core"
) -> dict:
    return {
        "submission_id": submission_id,
        "assignment_id": assignment_id,
        "student_id": "student-2",  # должен быть проигнорирован
        "content": {
            "text": "Line one.\n\nLine three.",
            "code": "def solve(data):\n    result = []\n    return result",
        },
        "ai_declaration": {
            "used": True,
            "tools": ["ChatGPT"],
            "details": "test",
        },
    }


def test_http_access_control_idempotency_and_reports(tmp_path: Path) -> None:
    async def scenario() -> None:
        runtime = build_runtime(
            _settings(tmp_path),
            assignment_catalog=make_assignments(),
            auth=_auth(),
            run_recorder=NoopRunRecorder(),
        )
        app = create_app(runtime, start_on_lifespan=False)
        await runtime.start(recover=False)
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                created = await client.post(
                    "/submissions",
                    json=_submission_body("api-1"),
                    headers=STUDENT,
                )
                assert created.status_code == 201
                assert created.json()["student_id"] == "student-1"
                assert created.json()["created"] is True

                # Чужой student и teacher другого задания не видят сдачу.
                assert (
                    await client.get(
                        "/submissions/api-1/reports", headers=OTHER_STUDENT
                    )
                ).status_code == 404
                assert (
                    await client.get(
                        "/submissions/api-1/reports", headers=OTHER_TEACHER
                    )
                ).status_code == 404
                assert (
                    await client.get(
                        "/submissions/api-1/reports", headers=TEACHER
                    )
                ).status_code == 200

                # Повтор idempotency_key возвращает тот же job.
                first = await client.post(
                    "/submissions/api-1/analysis",
                    json={
                        "analyzer_id": "model-stub",
                        "idempotency_key": "http-key",
                    },
                    headers=STUDENT,
                )
                assert first.status_code == 202
                job_id = first.json()["job"]["job_id"]
                second = await client.post(
                    "/submissions/api-1/analysis",
                    json={
                        "analyzer_id": "model-stub",
                        "idempotency_key": "http-key",
                    },
                    headers=STUDENT,
                )
                assert second.status_code == 202
                assert second.json()["created"] is False
                assert second.json()["job"]["job_id"] == job_id

                # Тот же ключ с другой сдачей -> 409.
                await client.post(
                    "/submissions",
                    json=_submission_body("api-2", "lab2-similarity"),
                    headers=STUDENT,
                )
                conflict = await client.post(
                    "/submissions/api-2/analysis",
                    json={
                        "analyzer_id": "model-stub",
                        "idempotency_key": "http-key",
                    },
                    headers=STUDENT,
                )
                assert conflict.status_code == 409
                assert conflict.json()["code"] == "idempotency_conflict"

                job = await runtime.service.wait_finished(job_id, timeout=20)
                assert job.status is JobStatus.SUCCEEDED

                own_job = await client.get(f"/jobs/{job_id}", headers=STUDENT)
                assert own_job.status_code == 200
                assert own_job.json()["job"]["status"] == "succeeded"
                assert (
                    await client.get(f"/jobs/{job_id}", headers=OTHER_STUDENT)
                ).status_code == 404
                assert (
                    await client.get(f"/jobs/{job_id}", headers=TEACHER)
                ).status_code == 200
                assert (
                    await client.get(f"/jobs/{job_id}", headers=OTHER_TEACHER)
                ).status_code == 404

                reports = await client.get(
                    "/submissions/api-1/reports", headers=STUDENT
                )
                assert reports.status_code == 200
                payload = reports.json()
                assert len(payload["reports"]) == 1
                assert payload["reports"][0]["submission_id"] == "api-1"
                assert payload["jobs"][0]["model_version"] == "stub-v1"
                assert payload["jobs"][0]["config_hash"]
                assert payload["jobs"][0]["batch_size"] == 4
                assert payload["jobs"][0]["mlflow_run_id"] is None

                serialized = json.dumps(payload)
                assert "student-token" not in serialized
                assert "teacher-token" not in serialized

                # Teacher видит отчёты своего задания, но не чужого.
                assert (
                    await client.get(
                        "/submissions/api-2/reports", headers=TEACHER
                    )
                ).status_code == 404
                assert (
                    await client.get(
                        "/submissions/api-2/reports", headers=OTHER_TEACHER
                    )
                ).status_code == 200

                missing = await client.get("/jobs/no-such-job", headers=STUDENT)
                assert missing.status_code == 404
                unauthorized = await client.get(
                    "/submissions/api-1/reports"
                )
                assert unauthorized.status_code == 401
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_http_queue_overflow_and_cancel(tmp_path: Path) -> None:
    async def scenario() -> None:
        first_adapter = ControllableTestAdapter("slow", block=True)
        second_adapter = ControllableTestAdapter("slow", block=True)
        adapter_iterator = iter([first_adapter, second_adapter])
        spec = AnalyzerSpec(
            analyzer_id="slow",
            factory=lambda: next(adapter_iterator),
            analyzer_version="1.0",
            model_version="test-v1",
        )
        runtime = build_runtime(
            _settings(tmp_path, concurrency=1, queue=1),
            adapter_specs={"slow": spec},
            assignment_catalog=make_assignments(),
            auth=_auth(),
            run_recorder=NoopRunRecorder(),
        )
        app = create_app(runtime, start_on_lifespan=False)
        await runtime.start(recover=False)
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                for submission_id in ("q-1", "q-2", "q-3"):
                    response = await client.post(
                        "/submissions",
                        json=_submission_body(submission_id),
                        headers=STUDENT,
                    )
                    assert response.status_code == 201

                first = await client.post(
                    "/submissions/q-1/analysis",
                    json={"analyzer_id": "slow"},
                    headers=STUDENT,
                )
                assert first.status_code == 202
                first_id = first.json()["job"]["job_id"]
                assert await asyncio.to_thread(
                    first_adapter.wait_for_started, 1, 5.0
                )
                assert first_adapter.active_calls == 1

                second = await client.post(
                    "/submissions/q-2/analysis",
                    json={"analyzer_id": "slow"},
                    headers=STUDENT,
                )
                assert second.status_code == 202
                second_id = second.json()["job"]["job_id"]
                third = await client.post(
                    "/submissions/q-3/analysis",
                    json={"analyzer_id": "slow"},
                    headers=STUDENT,
                )
                assert third.status_code == 429
                assert third.json()["code"] == "queue_full"
                # Сдача сохранилась, хотя job не поставлен.
                stored = await client.get(
                    "/submissions/q-3/reports", headers=STUDENT
                )
                assert stored.status_code == 200
                assert stored.json()["reports"] == []

                # Отмена первого job во время выполнения.
                cancelled_first = await client.post(
                    f"/jobs/{first_id}/cancel", headers=STUDENT
                )
                assert cancelled_first.status_code == 200
                assert (
                    cancelled_first.json()["job"]["status"] == "cancelled"
                )
                first_done = await runtime.service.wait_finished(
                    first_id, timeout=10
                )
                assert first_done.status is JobStatus.CANCELLED
                assert await asyncio.to_thread(
                    first_adapter.finished_event.wait, 5.0
                )
                assert runtime.store.get_report(first_id) is None
                first_reports = await client.get(
                    "/submissions/q-1/reports", headers=STUDENT
                )
                assert first_reports.json()["reports"] == []

                # Свежий адаптер второго job должен реально стартовать и
                # быть отменён именно во время своего выполнения.
                assert await asyncio.to_thread(
                    second_adapter.wait_for_started, 1, 5.0
                )
                assert second_adapter.active_calls == 1
                assert first_adapter.calls == ("q-1",)
                assert second_adapter.calls == ("q-2",)

                cancelled_second = await client.post(
                    f"/jobs/{second_id}/cancel", headers=STUDENT
                )
                assert cancelled_second.status_code == 200
                assert (
                    cancelled_second.json()["job"]["status"] == "cancelled"
                )
                second_done = await runtime.service.wait_finished(
                    second_id, timeout=10
                )
                assert second_done.status is JobStatus.CANCELLED
                assert await asyncio.to_thread(
                    second_adapter.finished_event.wait, 5.0
                )
                assert runtime.store.get_report(second_id) is None
                second_reports = await client.get(
                    "/submissions/q-2/reports", headers=STUDENT
                )
                assert second_reports.json()["reports"] == []
        finally:
            first_adapter.release()
            second_adapter.release()
            await runtime.close()

    asyncio.run(scenario())
