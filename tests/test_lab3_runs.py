from __future__ import annotations

import asyncio
import json
from pathlib import Path

from lab3.adapters import ControllableTestAdapter
from lab3.auth import StaticTokenAuth
from lab3.catalog import AnalyzerSpec
from lab3.errors import ModelUnavailableError
from lab3.models import JobStatus
from lab3.runtime import Lab3Settings, build_runtime

from lab3_helpers import make_assignments, make_submission

ROOT = Path(__file__).resolve().parents[1]


def test_mlflow_runs_are_explicit_and_complete_in_reverse_order(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        import mlflow
        from mlflow.tracking import MlflowClient

        tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}"
        settings = Lab3Settings(
            db_path=tmp_path / "lab3.db",
            assignments_path=ROOT / "data" / "assignments.json",
            auth_path=ROOT / "data" / "auth.json",
            runs_dir=tmp_path / "runs",
            concurrency_limit=2,
            queue_limit=5,
            default_timeout_s=10.0,
            use_mlflow=True,
            mlflow_tracking_uri=tracking_uri,
        )
        first_adapter = ControllableTestAdapter("slow-a", block=True)
        second_adapter = ControllableTestAdapter(
            "slow-b", block=True, error=ModelUnavailableError("model down")
        )
        specs = {
            "slow-a": AnalyzerSpec(
                analyzer_id="slow-a",
                factory=lambda: first_adapter,
                analyzer_version="1.0",
                model_version="test-v1",
            ),
            "slow-b": AnalyzerSpec(
                analyzer_id="slow-b",
                factory=lambda: second_adapter,
                analyzer_version="1.0",
                model_version="test-v1",
            ),
        }
        runtime = build_runtime(
            settings,
            adapter_specs=specs,
            assignment_catalog=make_assignments(),
            auth=StaticTokenAuth.from_mapping(
                {"t": {"role": "student", "subject_id": "student-1"}}
            ),
        )
        await runtime.start(recover=False)
        try:
            first_submission = make_submission(
                0, assignment_id="lab1-python-core"
            )
            second_submission = make_submission(
                1, assignment_id="lab1-python-core"
            )
            for submission in (first_submission, second_submission):
                runtime.store.add_submission(
                    submission, f"hash-{submission.submission_id}"
                )
            first = await runtime.service.submit_analysis(
                first_submission.submission_id, "slow-a"
            )
            second = await runtime.service.submit_analysis(
                second_submission.submission_id, "slow-b"
            )
            assert await asyncio.to_thread(
                first_adapter.started_event.wait, 5.0
            )
            assert await asyncio.to_thread(
                second_adapter.started_event.wait, 5.0
            )

            first_job = runtime.store.get_job(first.job.job_id)
            second_job = runtime.store.get_job(second.job.job_id)
            assert first_job is not None and second_job is not None
            assert first_job.mlflow_run_id is not None
            assert second_job.mlflow_run_id is not None
            assert first_job.mlflow_run_id.startswith("mlflow://")
            assert second_job.mlflow_run_id.startswith("mlflow://")
            assert first_job.mlflow_run_id != second_job.mlflow_run_id
            # Глобальный active run не используется.
            assert mlflow.active_run() is None

            # Завершаем в обратном порядке: второй job раньше первого.
            second_adapter.release()
            second_done = await runtime.service.wait_finished(
                second.job.job_id, timeout=10
            )
            assert second_done.status is JobStatus.FAILED
            assert second_done.error_code == "model_unavailable"
            first_running = runtime.store.get_job(first.job.job_id)
            assert first_running is not None
            assert first_running.status is JobStatus.RUNNING

            first_adapter.release()
            first_done = await runtime.service.wait_finished(
                first.job.job_id, timeout=10
            )
            assert first_done.status is JobStatus.SUCCEEDED

            client = MlflowClient(tracking_uri=tracking_uri)
            first_run_id = first_job.mlflow_run_id[len("mlflow://") :]
            second_run_id = second_job.mlflow_run_id[len("mlflow://") :]
            first_run = client.get_run(first_run_id)
            second_run = client.get_run(second_run_id)

            assert first_run.info.status == "FINISHED"
            assert second_run.info.status == "FAILED"
            assert first_run.data.tags["job_id"] == first.job.job_id
            assert second_run.data.tags["job_id"] == second.job.job_id
            assert first_run.data.tags["status"] == "succeeded"
            assert second_run.data.tags["status"] == "failed"
            assert second_run.data.tags["error"] == "model_unavailable"
            assert "error" not in first_run.data.tags
            assert first_run.data.params["analyzer_id"] == "slow-a"
            assert second_run.data.params["analyzer_id"] == "slow-b"

            first_artifacts = {
                item.path for item in client.list_artifacts(first_run_id)
            }
            second_artifacts = {
                item.path for item in client.list_artifacts(second_run_id)
            }
            assert "report.json" in first_artifacts
            assert "report.json" not in second_artifacts

            downloaded = client.download_artifacts(
                first_run_id,
                "report.json",
                dst_path=str(tmp_path / "downloaded"),
            )
            report_path = Path(downloaded)
            if report_path.is_dir():
                report_path = report_path / "report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            assert report["submission_id"] == first_submission.submission_id
            assert report["analyzer_id"] == "slow-a"
        finally:
            first_adapter.release()
            second_adapter.release()
            await runtime.close()

    asyncio.run(scenario())
