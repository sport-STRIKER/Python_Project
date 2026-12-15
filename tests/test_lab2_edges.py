from __future__ import annotations

import io
import json
import runpy
import sys
import tokenize
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab2.cli import main
from lab2.corpus import (
    CorpusError,
    _submission_from_pair,
    pair_to_dict,
    read_pairs,
    read_submissions,
    split_families,
    split_for_family,
)
from lab2.experiment import (
    _collect_scores,
    _error_cases,
    run_experiment,
)
from lab2.generator import ALLOWED_TEMPLATES, corpus_summary, generate_corpus
from lab2.pairs import (
    ConstantModel,
    PairScore,
    evaluate,
    select_threshold,
    top_k,
    train_logistic_regression,
)
from lab2 import profiling as profiling_module
from lab2.profiling import (
    _current_rss_mib,
    _profile_tfidf,
    environment_info,
    main as profiling_main,
    profile_once,
    profile_scaling,
    synthetic_pairs as profiling_pairs,
)
from lab2.tfidf import TfIdfAnalyzer
from lab2.tokenizer import (
    EvidenceRange,
    TokenAnalyzer,
    _normalize_token,
    _tfidf_token,
    tokenize_code,
)
from lab2.tracking import LocalJsonTracker, create_tracker

ROOT = Path(__file__).resolve().parents[1]


def make_score(
    score: float | None,
    label: bool,
    *,
    template: bool = False,
    pair_id: str = "pair-1",
    family: str = "train-F01",
) -> PairScore:
    return PairScore(
        pair_id=pair_id,
        family_id=family,
        split=family.split("-")[0],
        submission_id_1="s1",
        submission_id_2="s2",
        student_id_1="st1",
        student_id_2="st2",
        assignment_id="lab2-similarity",
        derivation_relation=label,
        template_only=template,
        score_jaccard=score,
        score_tfidf=score,
        matches_template=template,
        score=score,
        undefined_reason=None if score is not None else "empty",
        evidence_1=(),
        evidence_2=(),
        template_lines_1=(),
        template_lines_2=(),
        error_1=None,
        error_2=None,
    )


def test_split_for_family_rejects_invalid_values():
    for value in ("F01", "train", "train-", "other-X"):
        with pytest.raises(ValueError):
            split_for_family(value)


def test_submission_from_pair_rejects_bad_side():
    pair = generate_corpus()[0]

    with pytest.raises(ValueError):
        _submission_from_pair(pair, 3)


def test_read_pairs_skips_blank_lines_and_read_submissions(tmp_path: Path):
    pair = generate_corpus()[0]
    path = tmp_path / "corpus.jsonl"
    path.write_text("\n" + pair.model_dump_json() + "\n\n", encoding="utf-8")

    assert list(read_pairs(path)) == [pair]
    assert list(read_submissions(path))


def test_split_families_detects_overlap_for_duck_typed_pairs():
    train = SimpleNamespace(family_id="same", split="train")
    test = SimpleNamespace(family_id="same", split="test")

    with pytest.raises(CorpusError, match="both splits"):
        split_families([train, test])


def test_pair_to_dict_returns_json_compatible_payload():
    pair = generate_corpus()[0]

    payload = pair_to_dict(pair)

    assert payload["pair_id"] == pair.pair_id
    assert isinstance(payload["derivation_relation"], bool)


def test_corpus_summary_counts_same_student_pairs():
    summary = corpus_summary(ROOT / "data" / "corpus.jsonl")

    assert summary["pairs"] == 53
    assert summary["same_student_pairs"] == 3


def test_cli_generate_and_summary(tmp_path: Path, capsys):
    output = tmp_path / "generated.jsonl"

    assert main(["generate", "--output", str(output), "--seed", "1"]) == 0
    capsys.readouterr()
    assert main(["summary", "--corpus", str(output)]) == 0

    summary = json.loads(capsys.readouterr().out)
    assert summary["pairs"] == 53


def test_cli_profile_oserror_returns_two(tmp_path: Path, capsys):
    assert main(
        [
            "profile",
            "--output",
            str(tmp_path),
            "--sizes",
            "1",
            "--repeats",
            "1",
        ]
    ) == 2

    assert "error:" in capsys.readouterr().err.lower()


def test_lab2_main_module(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["lab2", "summary", "--corpus", str(ROOT / "data" / "corpus.jsonl")],
    )

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("lab2.__main__", run_name="__main__")

    assert exc_info.value.code == 0
    assert "pairs" in capsys.readouterr().out


def test_run_experiment_rejects_empty_corpus():
    with pytest.raises(ValueError, match="train and test"):
        run_experiment([])


class _AllNegativeModel:
    coefficients = (0.0, 0.0, 0.0, 0.0)
    intercept = 0.0
    feature_names = ("jaccard", "tfidf", "matches_template", "undefined")

    def predict(self, scores):
        return [False for _ in scores]


class _AllPositiveModel(_AllNegativeModel):
    def predict(self, scores):
        return [True for _ in scores]


def test_error_cases_cover_false_negative_and_baseline_errors():
    scores = [
        make_score(0.9, True, pair_id="fn"),
        make_score(0.9, False, pair_id="baseline-fp"),
        make_score(0.9, True, pair_id="baseline-fn"),
    ]

    cases = _error_cases(scores, 0.0, _AllNegativeModel())
    kinds = {case.kind for case in cases}
    assert "false_negative" in kinds
    assert "baseline_false_positive" in kinds

    cases = _error_cases(scores, 1.5, _AllPositiveModel())
    kinds = {case.kind for case in cases}
    assert "baseline_false_negative" in kinds
    assert all(case.explanation for case in cases)


def _fake_pair(family: str, split: str, pair_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        pair_id=pair_id,
        family_id=family,
        split=split,
        submission_id_1=f"{pair_id}-1",
        submission_id_2=f"{pair_id}-2",
        student_id_1=f"{pair_id}-st1",
        student_id_2=f"{pair_id}-st2",
        assignment_id="lab2-similarity",
        derivation_relation=False,
        template_only=False,
        code_1="def solve(data):\n    result = []\n    return result\n",
        code_2="def solve(data):\n    result = []\n    return result\n",
    )


def test_collect_scores_rejects_family_overlap():
    analyzer = TokenAnalyzer(ALLOWED_TEMPLATES)
    tfidf = TfIdfAnalyzer().fit([["a", "b"]])
    train = _fake_pair("same", "train", "train-pair")
    test = _fake_pair("same", "test", "test-pair")

    with pytest.raises(CorpusError, match="both splits"):
        _collect_scores(lambda: [train, test], analyzer, tfidf)


def test_collect_scores_requires_train_and_test():
    analyzer = TokenAnalyzer(ALLOWED_TEMPLATES)
    tfidf = TfIdfAnalyzer().fit([["a", "b"]])
    train = _fake_pair("train-F01", "train", "train-pair")

    with pytest.raises(ValueError, match="train and test"):
        _collect_scores(lambda: [train], analyzer, tfidf)


def test_evaluate_requires_threshold_or_predictions():
    with pytest.raises(ValueError, match="either predictions or threshold"):
        evaluate([make_score(0.5, True)])


def test_evaluate_rejects_prediction_length_mismatch():
    with pytest.raises(ValueError, match="length must match"):
        evaluate([make_score(0.5, True)], predictions=[True, False])


def test_evaluate_counts_false_negative():
    result = evaluate([make_score(0.1, True)], threshold=0.5)

    assert result.matrix.false_negative == 1


def test_threshold_selection_skips_non_improving_candidate():
    scores = [
        make_score(0.2, True, pair_id="positive"),
        make_score(1.0, False, pair_id="negative"),
    ]

    selection = select_threshold(scores)

    assert 0.0 <= selection.threshold <= 1.0
    assert selection.candidates_evaluated >= 2


def test_cli_unknown_command_branch(monkeypatch):
    import lab2.cli as cli

    class FakeParser:
        def parse_args(self, argv):
            return SimpleNamespace(command="unknown")

        def error(self, message):
            raise SystemExit(2)

    monkeypatch.setattr(cli, "build_arg_parser", lambda: FakeParser())

    with pytest.raises(SystemExit):
        cli.main([])


def test_cli_module_entry_point(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["lab2", "summary", "--corpus", str(ROOT / "data" / "corpus.jsonl")],
    )

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("lab2.cli", run_name="__main__")

    assert exc_info.value.code == 0


def test_main_module_can_be_imported_without_execution():
    import importlib

    module = importlib.import_module("lab2.__main__")

    assert module.main is main


def test_constant_model_and_logistic_degenerate_training():
    assert isinstance(train_logistic_regression([]), ConstantModel)
    one_class = train_logistic_regression([make_score(0.5, False)])
    assert isinstance(one_class, ConstantModel)
    assert one_class.predict_proba([make_score(0.5, False)]) == [0.0]
    assert one_class.predict([make_score(0.5, False)]) == [False]


def test_top_k_rejects_non_positive_k():
    target = next(iter_submissions_from_corpus())
    analyzer = TokenAnalyzer(ALLOWED_TEMPLATES)

    with pytest.raises(ValueError, match="positive"):
        top_k(target, [], analyzer, k=0)


def test_top_k_uses_tfidf_when_fitted():
    submissions = list(iter_submissions_from_corpus())
    target, other = submissions[0], submissions[1]
    analyzer = TokenAnalyzer(ALLOWED_TEMPLATES)
    tfidf = TfIdfAnalyzer().fit_submissions(submissions, analyzer)

    result = top_k(target, [target, other], analyzer, tfidf, k=1)

    assert result.matches
    assert result.matches[0].score_tfidf is not None


def iter_submissions_from_corpus():
    from lab2.corpus import iter_submissions

    return iter_submissions(generate_corpus())


def test_profile_scaling_rejects_invalid_arguments():
    with pytest.raises(ValueError, match="repeats"):
        profile_scaling(repeats=0)
    with pytest.raises(ValueError, match="sizes"):
        profile_scaling(sizes=(0,))


def test_tfidf_rejects_invalid_ngram_range_and_empty_transform():
    with pytest.raises(ValueError, match="ngram_range"):
        TfIdfAnalyzer(ngram_range=(0, 3))
    with pytest.raises(ValueError, match="ngram_range"):
        TfIdfAnalyzer(ngram_range=(3, 2))

    analyzer = TfIdfAnalyzer().fit([["a", "b"]])
    assert analyzer.transform([]) is None
    assert TfIdfAnalyzer(ngram_range=(2, 2)).fit([["a", "b"]]).transform(["a"]) is None


def test_profile_once_samples_more_than_one_pair():
    analyzer = TokenAnalyzer(ALLOWED_TEMPLATES)
    tfidf = _profile_tfidf(analyzer)

    wall, heap, rss = profile_once(
        profiling_pairs(2), analyzer, tfidf
    )

    assert wall >= 0
    assert heap >= 0
    assert rss > 0


def test_current_rss_falls_back_to_ru_maxrss(monkeypatch):
    def broken_open(*args, **kwargs):
        raise OSError("no /proc")

    monkeypatch.setattr("builtins.open", broken_open)

    assert _current_rss_mib() > 0


def test_current_rss_falls_back_when_vmrss_is_absent(monkeypatch):
    monkeypatch.setattr(
        "builtins.open", lambda *args, **kwargs: io.StringIO("Other: 1\n")
    )

    assert _current_rss_mib() > 0


def test_profiling_worker_failure_is_reported(monkeypatch):
    class FailedProcess:
        returncode = 1
        stderr = "boom"
        stdout = ""

    monkeypatch.setattr(
        profiling_module.subprocess, "run", lambda *args, **kwargs: FailedProcess()
    )

    with pytest.raises(RuntimeError, match="boom"):
        profiling_module._run_worker(1, 1)


def test_profiling_module_entry_point(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["lab2.profiling", "--worker", "1", "--seed", "1"]
    )

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("lab2.profiling", run_name="__main__")

    assert exc_info.value.code == 0
    assert "baseline" in capsys.readouterr().out


def test_profiling_worker_cli(capsys):
    assert profiling_main(["--worker", "1", "--seed", "3"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["wall"] >= 0
    assert payload["heap"] >= 0
    assert payload["baseline"] > 0
    assert payload["delta"] >= 0

    with pytest.raises(SystemExit):
        profiling_main([])


def test_environment_info_handles_missing_optional_modules(monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn", None)
    monkeypatch.setitem(sys.modules, "mlflow", None)

    info = environment_info(seed=1)

    assert info["scikit_learn"] == "missing"
    assert info["mlflow"] == "missing"


def test_tfidf_transform_requires_fit():
    with pytest.raises(RuntimeError):
        TfIdfAnalyzer().transform(["a"])


def test_evidence_rejects_invalid_range():
    with pytest.raises(ValueError, match="invalid evidence"):
        EvidenceRange(source="code", line_start=0, line_end=1)


def test_tokenizer_covers_string_and_invalid_token(monkeypatch):
    string_features = tokenize_code('x = "hello"\n', ALLOWED_TEMPLATES)
    assert any(item.startswith("STR:") for item in string_features.tfidf_tokens)

    fake_tokens = [
        tokenize.TokenInfo(tokenize.NAME, "x", (1, 0), (1, 1), "x"),
        tokenize.TokenInfo(tokenize.ERRORTOKEN, " ", (1, 1), (1, 2), "x "),
        tokenize.TokenInfo(tokenize.ERRORTOKEN, "$", (1, 2), (1, 3), "x $"),
        tokenize.TokenInfo(tokenize.NEWLINE, "\n", (1, 3), (1, 4), "x $"),
        tokenize.TokenInfo(tokenize.ENDMARKER, "", (2, 0), (2, 0), ""),
    ]
    monkeypatch.setattr(
        tokenize, "generate_tokens", lambda _readline: iter(fake_tokens)
    )
    invalid = tokenize_code("x $", ALLOWED_TEMPLATES)
    assert invalid.error == "tokenize: invalid token"


def test_normalize_and_tfidf_fallback_for_service_token():
    token = tokenize.TokenInfo(tokenize.ENDMARKER, "", (1, 0), (1, 0), "")

    assert _normalize_token(token) == f"T:{tokenize.ENDMARKER}"
    assert _tfidf_token(token).startswith("T:")


def test_token_analyzer_exposes_allowed_templates():
    analyzer = TokenAnalyzer(ALLOWED_TEMPLATES)

    assert analyzer.allowed_templates == ALLOWED_TEMPLATES


def test_local_tracker_requires_start_and_logs_artifact(tmp_path: Path):
    tracker = LocalJsonTracker(tmp_path)
    assert tracker.run_dir is None

    with pytest.raises(RuntimeError, match="start_run"):
        tracker.log_dict({}, "x.json")

    tracker.start_run("run")
    source = tmp_path / "artifact.txt"
    source.write_text("x", encoding="utf-8")
    tracker.log_artifact(source)
    tracker.log_param("p", 1)
    tracker.log_metric("m", 0.5)
    tracker.end_run()

    assert tracker.run_dir is not None
    assert (tracker.run_dir / "params.json").exists()
    assert (tracker.run_dir / "artifacts" / "artifact.txt").exists()


def test_create_tracker_uses_tracking_dir_and_falls_back(tmp_path: Path, monkeypatch):
    tracker = create_tracker(
        tmp_path / "artifacts",
        use_mlflow=True,
        tracking_dir=tmp_path / "tracking",
        experiment_name="lab2-test",
    )
    assert tracker.kind == "mlflow"

    monkeypatch.setitem(sys.modules, "mlflow", None)
    fallback = create_tracker(
        tmp_path / "artifacts", use_mlflow=True, experiment_name="lab2-test"
    )
    assert fallback.kind == "local-json"


def test_mlflow_tracker_handles_existing_experiment_and_artifact(tmp_path: Path):
    pytest.importorskip("mlflow")
    tracker = create_tracker(
        tmp_path / "artifacts",
        use_mlflow=True,
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}",
        experiment_name="lab2-existing",
    )
    source = tmp_path / "artifact.txt"
    source.write_text("x", encoding="utf-8")

    for run_name in ("run-1", "run-2"):
        tracker.start_run(run_name)
        tracker.log_artifact(source)
        tracker.end_run()

    assert (tmp_path / "mlflow.db").exists()
