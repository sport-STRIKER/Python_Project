from __future__ import annotations

import asyncio
import json
from dataclasses import replace

from lab1.analysis.contracts import AnalysisContext
from lab3.adapters import build_baseline_adapter
from lab3.catalog import build_default_catalog
from lab3.measurements import run_benchmark, write_benchmark
from lab3.models import AnalysisConfig, JobStatus

from lab3_helpers import make_assignments, make_runtime, make_submission


def test_benchmark_has_delay_and_cpu_rows(tmp_path) -> None:
    report = run_benchmark(
        jobs=4, delay_s=0.01, repeats=1, cpu_iterations=1000
    )
    payload = report.as_dict()
    assert {row["mode"] for row in payload["rows"]} == {
        "delay-io",
        "cpu-sequential",
        "cpu-threads",
        "cpu-processes",
    }
    delay_rows = [
        row for row in payload["rows"] if row["mode"] == "delay-io"
    ]
    assert delay_rows[0]["concurrency"] == 1
    assert delay_rows[1]["concurrency"] == 3
    assert all(row["throughput_per_s"] > 0 for row in payload["rows"])
    assert all(row["errors"] == 0 for row in payload["rows"])
    assert "jobs" in payload["load_model"]

    output = write_benchmark(report, tmp_path / "bench.json")
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["rows"] == payload["rows"]


def test_benchmark_counts_injected_cpu_failures() -> None:
    report = run_benchmark(
        jobs=4,
        delay_s=0.0,
        repeats=1,
        cpu_iterations=100,
        cpu_fail_indices={1},
    )
    rows = {row.mode: row for row in report.rows if row.mode != "delay-io"}
    assert rows["cpu-sequential"].errors == 1
    assert rows["cpu-threads"].errors == 1
    assert rows["cpu-processes"].errors == 1
    assert all(row["errors"] == 0 for row in report.as_dict()["rows"] if row["mode"] == "delay-io")
    assert "cpu_fail_indices=[1]" in report.load_model


def test_batch_size_and_config_hash_are_fixed_in_job() -> None:
    config = AnalysisConfig(batch_size=7, max_model_concurrency=2)
    changed = replace(config, batch_size=8)
    assert config.config_hash != changed.config_hash

    adapter = build_baseline_adapter(config)
    assert adapter.batch_size == 7
    assert adapter.max_active_calls == 0

    submission = make_submission(0)
    report = adapter.analyze(
        submission,
        AnalysisContext(
            assignment=make_assignments().get(submission.assignment_id)
        ),
    )
    assert report.metadata["batch_size"] == 7
    assert report.metadata["model_version"] == "stub-v1"


def test_baseline_and_external_adapter_share_job_management() -> None:
    async def scenario() -> None:
        catalog = build_default_catalog(AnalysisConfig())
        runtime = await make_runtime(
            adapters={
                analyzer_id: catalog.create(analyzer_id)
                for analyzer_id in ("model-stub", "model-external")
            },
            concurrency=2,
            queue_limit=5,
        )
        await runtime.start()
        try:
            submission = make_submission(0)
            runtime.store.add_submission(
                submission, f"hash-{submission.submission_id}"
            )
            first = await runtime.service.submit_analysis(
                submission.submission_id, "model-stub"
            )
            second = await runtime.service.submit_analysis(
                submission.submission_id, "model-external"
            )
            jobs = await asyncio.gather(
                runtime.service.wait_finished(first.job.job_id, timeout=20),
                runtime.service.wait_finished(second.job.job_id, timeout=20),
            )
            assert all(job.status is JobStatus.SUCCEEDED for job in jobs)
            reports = {
                job.analyzer_id: runtime.store.get_report(job.job_id)
                for job in jobs
            }
            assert reports["model-stub"].analyzer_id == "model-stub"
            assert reports["model-external"].analyzer_id == "model-external"
            assert first.job.config_hash != second.job.config_hash
        finally:
            await runtime.close()

    asyncio.run(scenario())
