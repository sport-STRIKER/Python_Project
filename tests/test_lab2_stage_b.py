from __future__ import annotations

import json
from pathlib import Path

import pytest

from lab2.cli import main
from lab2.corpus import iter_submissions, read_pairs
from lab2.experiment import (
    run_experiment,
    run_experiment_from_path,
    write_experiment_artifacts,
)
from lab2.generator import ALLOWED_TEMPLATES, generate_corpus
from lab2.pairs import (
    InvalidModelOutput,
    LogisticPairModel,
    build_pair_score,
    validate_probabilities,
)
from lab2.profiling import profile_scaling, synthetic_pairs
from lab2.tokenizer import TokenAnalyzer
from lab2.tracking import create_tracker, run_and_log

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def result():
    return run_experiment(generate_corpus())


def test_experiment_split_has_no_family_leakage(result):
    assert result.train_families
    assert result.test_families
    assert set(result.train_families).isdisjoint(result.test_families)
    assert set(result.train_pair_ids).isdisjoint(result.test_pair_ids)
    assert all(item.startswith("train-") for item in result.train_families)
    assert all(item.startswith("test-") for item in result.test_families)


def test_tfidf_is_fitted_on_train_submissions_only(result):
    pairs = generate_corpus()
    train = [pair for pair in pairs if pair.split == "train"]
    train_ids = {item.submission_id for item in iter_submissions(train)}
    all_ids = {item.submission_id for item in iter_submissions(pairs)}

    assert result.tfidf_documents == len(train_ids)
    assert result.tfidf_documents < len(all_ids)


def test_experiment_metrics_are_in_range(result):
    for evaluation in (
        result.baseline_train,
        result.baseline_test,
        result.model_train,
        result.model_test,
    ):
        assert 0.0 <= evaluation.precision <= 1.0
        assert 0.0 <= evaluation.recall <= 1.0
        assert 0.0 <= evaluation.f1 <= 1.0
        assert 0.0 <= evaluation.undefined_rate <= 1.0
        assert evaluation.matrix.total > 0


def test_baseline_has_perfect_test_separation_on_this_corpus(result):
    assert result.baseline_test.f1 == 1.0
    assert result.baseline_test.matrix.false_positive == 0
    assert result.baseline_test.matrix.false_negative == 0


def test_config_is_loaded_from_assignments_and_deterministic(result):
    again = run_experiment(generate_corpus())

    assert result.config["allowed_templates"] == list(ALLOWED_TEMPLATES)
    assert result.config["report_version"] == "lab2-report-v1"
    assert result.config["ngram_range"] == [1, 3]
    assert len(result.config_hash) == 64
    assert again.config_hash == result.config_hash
    assert again.fingerprint == result.fingerprint


def test_changed_assignment_templates_change_config_and_fingerprint(tmp_path: Path):
    payload = json.loads((ROOT / "data" / "assignments.json").read_text(encoding="utf-8"))
    for assignment in payload["assignments"]:
        if assignment["assignment_id"] == "lab2-similarity":
            assignment["allowed_templates"] = [
                "def solve(data):",
                "    return result",
                "    return None",
            ]
    path = tmp_path / "assignments.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="differ"):
        run_experiment(generate_corpus(), assignment_catalog_path=path)

    changed = run_experiment(
        generate_corpus(),
        assignment_catalog_path=path,
        allow_custom_templates=True,
    )
    baseline = run_experiment(generate_corpus())

    assert changed.config_hash != baseline.config_hash
    assert changed.fingerprint != baseline.fingerprint


def test_review_required_matches_threshold_and_metrics(result):
    table = {item.pair_id: item for item in result.review_table}

    assert set(table) == set(result.test_pair_ids)
    assert result.review_required_count == result.baseline_test.predicted_positive
    assert len(result.review_required_test) == result.review_required_count
    for item in table.values():
        if item.score is None:
            assert item.review_required is False
        else:
            assert item.review_required == (item.score >= result.threshold)
    for pair_id in result.review_required_test:
        assert table[pair_id].score >= result.threshold


def test_model_is_compared_with_baseline(result):
    assert result.model_kind == "LogisticPairModel"
    assert len(result.model_coefficients) == len(result.feature_names)
    assert result.model_test.matrix.total == result.baseline_test.matrix.total


def test_error_analysis_contains_at_least_three_cases(result):
    assert len(result.error_cases) >= 3
    kinds = {case.kind for case in result.error_cases}
    assert "template_false_positive" in kinds
    for case in result.error_cases:
        assert case.explanation
        assert case.pair_id


def test_error_evidence_is_inside_source_lines(result):
    pairs = {pair.pair_id: pair for pair in generate_corpus()}
    for case in result.error_cases:
        pair = pairs[case.pair_id]
        for evidence in case.evidence_1:
            assert 1 <= evidence.line_start <= evidence.line_end <= len(
                pair.code_1.splitlines()
            )
        for evidence in case.evidence_2:
            assert 1 <= evidence.line_start <= evidence.line_end <= len(
                pair.code_2.splitlines()
            )


def test_experiment_is_reproducible():
    first = run_experiment(generate_corpus())
    second = run_experiment(generate_corpus())

    assert first.fingerprint == second.fingerprint
    assert first.as_dict() == second.as_dict()


def test_streaming_experiment_matches_in_memory_experiment():
    in_memory = run_experiment(generate_corpus())
    streamed = run_experiment_from_path(ROOT / "data" / "corpus.jsonl")

    assert streamed.fingerprint == in_memory.fingerprint
    assert streamed.as_dict() == in_memory.as_dict()


def test_experiment_artifacts_are_written(tmp_path: Path, result):
    files = write_experiment_artifacts(result, tmp_path)

    assert set(files) == {"experiment", "metrics", "split", "errors"}
    for path in files.values():
        assert path.exists()
        json.loads(path.read_text(encoding="utf-8"))
    split = json.loads(files["split"].read_text(encoding="utf-8"))
    assert set(split["train_families"]).isdisjoint(split["test_families"])
    assert split["review_required_count"] == result.review_required_count
    assert split["review_required_test"] == list(result.review_required_test)
    assert split["config_hash"] == result.config_hash


def test_local_tracker_fallback_logs_params_metrics_and_artifacts(tmp_path: Path):
    pairs = list(read_pairs(ROOT / "data" / "corpus.jsonl"))
    logged = run_and_log(
        pairs, tmp_path / "artifacts", seed=20261204, use_mlflow=False
    )

    assert logged.tracker_kind == "local-json"
    assert logged.files["metrics"].exists()
    run_dir = tmp_path / "artifacts" / "local_runs" / logged.run_name
    params = json.loads((run_dir / "params.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert params["seed"] == 20261204
    assert params["train_pairs"] > 0
    assert metrics["baseline_test_f1"] == 1.0
    assert (run_dir / "experiment.json").exists()
    assert (run_dir / "split.json").exists()
    assert (run_dir / "errors.json").exists()


def test_mlflow_tracker_records_a_run(tmp_path: Path):
    pytest.importorskip("mlflow")
    tracker = create_tracker(
        tmp_path / "artifacts",
        use_mlflow=True,
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}",
        experiment_name="lab2-test",
    )
    assert tracker.kind == "mlflow"

    tracker.start_run("run-1")
    try:
        tracker.log_param("seed", 1)
        tracker.log_metric("f1", 0.5)
        tracker.log_dict({"ok": True}, "split.json")
    finally:
        tracker.end_run()

    assert (tmp_path / "mlflow.db").exists()
    assert list((tmp_path / "artifacts" / "mlartifacts").rglob("split.json"))


def test_invalid_model_output_is_rejected():
    validate_probabilities([0.0, 0.5, 1.0])

    for value in (float("nan"), float("inf"), -0.1, 1.1):
        with pytest.raises(InvalidModelOutput):
            validate_probabilities([value])


@pytest.mark.parametrize("bad_probability", [float("nan"), 1.5])
def test_logistic_model_rejects_invalid_probability_from_estimator(bad_probability):
    class BrokenEstimator:
        coef_ = [[0.0, 0.0, 0.0, 0.0]]
        intercept_ = [0.0]

        def predict_proba(self, matrix):
            return [[0.5, bad_probability] for _ in matrix]

    pair = generate_corpus()[0]
    score = build_pair_score(pair, TokenAnalyzer(ALLOWED_TEMPLATES))
    model = LogisticPairModel(BrokenEstimator())

    with pytest.raises(InvalidModelOutput):
        model.predict_proba([score])


def test_profiling_repeats_and_reports_medians():
    report = profile_scaling(sizes=(10, 50), repeats=2, seed=7)

    assert [row.records for row in report.rows] == [10, 50]
    for row in report.rows:
        assert row.runs == 2
        assert row.median_wall_s > 0
        assert row.median_python_heap_mb > 0
        assert row.median_baseline_rss_mb > 0
        assert row.median_peak_rss_mb > 0
        assert row.median_delta_rss_mb >= 0
        assert len(row.wall_runs_s) == 2
        assert len(row.python_heap_runs_mb) == 2
        assert len(row.baseline_rss_runs_mb) == 2
        assert len(row.rss_runs_mb) == 2
        assert len(row.delta_rss_runs_mb) == 2
    assert report.environment["seed"] == "7"
    assert len(synthetic_pairs(10)) == 10


def test_cli_evaluate_writes_artifacts(tmp_path: Path, capsys):
    artifacts = tmp_path / "artifacts"
    code = main(
        [
            "evaluate",
            "--corpus",
            str(ROOT / "data" / "corpus.jsonl"),
            "--artifacts",
            str(artifacts),
            "--no-mlflow",
        ]
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["threshold"] == 1.0
    assert payload["baseline_test"]["f1"] == 1.0
    assert payload["tracker"] == "local-json"
    assert (artifacts / "experiment.json").exists()


def test_cli_profile_smoke(tmp_path: Path, capsys):
    output = tmp_path / "profile.json"
    code = main(
        [
            "profile",
            "--output",
            str(output),
            "--sizes",
            "10",
            "--repeats",
            "1",
        ]
    )

    assert code == 0
    assert output.exists()
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["rows"][0]["records"] == 10


def test_cli_missing_corpus_returns_two(tmp_path: Path, capsys):
    code = main(
        [
            "evaluate",
            "--corpus",
            str(tmp_path / "missing.jsonl"),
            "--artifacts",
            str(tmp_path / "artifacts"),
            "--no-mlflow",
        ]
    )

    assert code == 2
    assert "file not found" in capsys.readouterr().err.lower()
