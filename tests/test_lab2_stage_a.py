from __future__ import annotations

import json
from pathlib import Path

import pytest

from lab2.corpus import (
    CorpusError,
    PairRecord,
    SubmissionView,
    check_no_content_overlap,
    iter_submissions,
    read_pairs,
    split_families,
)
from lab2.generator import generate_corpus, write_corpus
from lab2.pairs import build_pair_score, top_k
from lab2.tfidf import TfIdfAnalyzer
from lab2.tokenizer import (
    TokenAnalyzer,
    compare_token_features,
    jaccard,
    tokenize_code,
)

ALLOWED = ("def solve(data):", "    return result")

CODE_A = (
    "def solve(data):\n"
    "    result = []\n"
    "    for item in data:\n"
    "        result.append(item + 1)\n"
    "    return result\n"
)
CODE_A_FORMATTED = (
    "def solve(data):  \n"
    "\n"
    "    result = []  \n"
    "\n"
    "    for item in data:  \n"
    "        result.append(item + 1)  \n"
    "    return result  \n"
)
CODE_A_RENAMED = (
    "def solve(data):\n"
    "    result = []\n"
    "    for element in data:\n"
    "        result.append(element + 1)\n"
    "    return result\n"
)
CODE_B = (
    "def solve(data):\n"
    "    result = []\n"
    "    for item in data:\n"
    "        result.append(str(item).upper())\n"
    "    return result\n"
)


def make_pair(**overrides) -> PairRecord:
    values = {
        "pair_id": "pair-1",
        "submission_id_1": "s1",
        "submission_id_2": "s2",
        "student_id_1": "st1",
        "student_id_2": "st2",
        "assignment_id": "lab2-similarity",
        "family_id": "train-F01",
        "derivation_relation": True,
        "template_only": False,
        "code_1": CODE_A,
        "code_2": CODE_A,
        "text_1": "text one",
        "text_2": "text two",
    }
    values.update(overrides)
    return PairRecord(**values)


def test_exact_copy_has_maximum_similarity():
    comparison = TokenAnalyzer(ALLOWED).compare(CODE_A, CODE_A)

    assert comparison.score == 1.0
    assert comparison.undefined is False
    assert comparison.shared_trigrams > 0
    assert comparison.evidence_1
    assert comparison.evidence_2


def test_formatting_change_keeps_token_similarity():
    comparison = TokenAnalyzer(ALLOWED).compare(CODE_A, CODE_A_FORMATTED)

    assert comparison.score == 1.0


def test_renamed_variables_keep_token_similarity():
    comparison = TokenAnalyzer(ALLOWED).compare(CODE_A, CODE_A_RENAMED)

    assert comparison.score == 1.0


def test_independent_solution_has_lower_similarity():
    comparison = TokenAnalyzer(ALLOWED).compare(CODE_A, CODE_B)

    assert comparison.score is not None
    assert comparison.score < 1.0
    assert comparison.undefined is False


def test_final_score_is_jaccard_not_tfidf_maximum():
    pair = make_pair()
    analyzer = TokenAnalyzer(ALLOWED)
    tfidf = TfIdfAnalyzer().fit_submissions(
        iter_submissions([make_pair()]), analyzer
    )
    score = build_pair_score(pair, analyzer, tfidf)

    assert score.score == score.score_jaccard
    assert score.score_tfidf is not None


def test_template_lines_are_excluded_and_reported():
    analyzer = TokenAnalyzer(ALLOWED)
    features = analyzer.features(CODE_A)
    comparison = analyzer.compare(CODE_A, CODE_A)

    assert features.template_lines == (1, 5)
    assert comparison.matches_template is True
    assert comparison.template_lines_1 == (1, 5)


def test_template_only_code_has_no_token_features():
    template_only = "def solve(data):\n    return result\n"
    comparison = TokenAnalyzer(ALLOWED).compare(template_only, template_only)

    assert comparison.score is None
    assert comparison.undefined_reason == "empty_token_features"


def test_empty_input_is_undefined():
    comparison = TokenAnalyzer(ALLOWED).compare("", "")

    assert comparison.score is None
    assert comparison.undefined_reason == "empty_token_features"
    assert comparison.evidence_1 == ()


def test_syntax_error_is_reported_without_score():
    comparison = TokenAnalyzer(ALLOWED).compare("def solve(:\n", CODE_A)

    assert comparison.score is None
    assert comparison.undefined_reason == "syntax_error"
    assert comparison.error_1 is not None
    assert comparison.error_2 is None


def test_evidence_ranges_are_inside_source_lines():
    comparison = TokenAnalyzer(ALLOWED).compare(CODE_A, CODE_A_RENAMED)
    line_count = len(CODE_A.splitlines())

    for evidence in comparison.evidence_1 + comparison.evidence_2:
        assert evidence.source == "code"
        assert 1 <= evidence.line_start <= evidence.line_end <= line_count


def test_jaccard_returns_none_for_empty_union():
    assert jaccard([], []) is None
    assert jaccard([("a", "b", "c")], [("a", "b", "c")]) == 1.0


def test_self_match_is_undefined():
    pair = make_pair(submission_id_1="same", submission_id_2="same")
    score = build_pair_score(pair, TokenAnalyzer(ALLOWED))

    assert score.score is None
    assert score.undefined_reason == "self_match"


def test_repeated_versions_of_one_student_are_not_scored_as_copies():
    pair = make_pair(
        submission_id_1="s-v1",
        submission_id_2="s-v2",
        student_id_1="st1",
        student_id_2="st1",
    )
    score = build_pair_score(pair, TokenAnalyzer(ALLOWED))

    assert score.score is None
    assert score.undefined_reason == "same_student_versions"


def test_jaccard_is_symmetric_set_ratio_not_one_sided_overlap():
    analyzer = TokenAnalyzer(ALLOWED)
    left = analyzer.features(CODE_A)
    right = analyzer.features(CODE_B)
    comparison = compare_token_features(left, right)
    reverse = compare_token_features(right, left)

    expected = jaccard(left.trigrams, right.trigrams)
    one_sided = len(left.trigrams & right.trigrams) / len(left.trigrams)

    assert comparison.score == pytest.approx(expected)
    assert comparison.score == pytest.approx(reverse.score)
    assert comparison.score != pytest.approx(one_sided)


def test_tfidf_requires_fit_and_uses_train_documents():
    analyzer = TfIdfAnalyzer()
    with pytest.raises(RuntimeError):
        analyzer.similarity(["a"], ["a"])

    analyzer.fit([["a", "b"], ["a", "c"], ["b", "c"]])
    assert analyzer.fitted is True
    assert analyzer.document_count == 3
    assert analyzer.vocabulary_size == 6
    assert analyzer.similarity(["a", "b"], ["a", "b"]) == 1.0


def test_tfidf_empty_fit_returns_undefined_similarity():
    analyzer = TfIdfAnalyzer().fit([[], []])

    assert analyzer.fitted is True
    assert analyzer.vocabulary_size == 0
    assert analyzer.similarity(["a"], ["a"]) is None


def test_tfidf_fit_submissions_uses_token_features():
    pairs = generate_corpus()
    train = [pair for pair in pairs if pair.split == "train"]
    analyzer = TokenAnalyzer(ALLOWED)
    tfidf = TfIdfAnalyzer().fit_submissions(iter_submissions(train), analyzer)

    assert tfidf.fitted is True
    assert tfidf.document_count > 0
    assert tfidf.vocabulary_size > 0


def test_top_k_ranks_by_the_same_score_as_pair_scores():
    analyzer = TokenAnalyzer(ALLOWED)
    target = iter_submissions([make_pair()]).__next__()
    other = iter_submissions(
        [
            make_pair(
                submission_id_1="other",
                submission_id_2="other",
                student_id_1="st9",
                code_1=CODE_B,
            )
        ]
    ).__next__()
    tfidf = TfIdfAnalyzer().fit_submissions([target, other], analyzer)

    result = top_k(target, [other], analyzer, tfidf, k=1)
    pair_score = build_pair_score(make_pair(code_2=CODE_B), analyzer, tfidf)

    assert pair_score.score_tfidf != pair_score.score_jaccard
    assert result.matches[0].score == pytest.approx(pair_score.score_jaccard)
    assert result.matches[0].score_tfidf is not None


def test_top_k_excludes_self_and_other_assignment():
    target = iter_submissions([make_pair()]).__next__()
    other = iter_submissions(
        [make_pair(submission_id_1="s3", submission_id_2="s3", student_id_1="st3")]
    ).__next__()
    same_student = iter_submissions(
        [make_pair(submission_id_1="s4", student_id_1="st1", submission_id_2="s4")]
    ).__next__()
    other_assignment = iter_submissions(
        [make_pair(submission_id_1="s5", submission_id_2="s5", assignment_id="other")]
    ).__next__()

    result = top_k(
        target,
        [target, other, same_student, other_assignment],
        TokenAnalyzer(ALLOWED),
        k=5,
    )

    assert result.skipped_self == 1
    assert result.skipped_other_assignment == 1
    assert [item.submission.submission_id for item in result.matches] == ["s3"]
    assert [item.submission.submission_id for item in result.same_student] == ["s4"]


def test_iter_submissions_keeps_only_hashes_not_full_views():
    generator = iter_submissions(generate_corpus())
    first = next(generator)
    assert isinstance(first, SubmissionView)
    seen = generator.gi_frame.f_locals["seen"]
    assert seen
    assert all(
        isinstance(value, tuple) and len(value) == 4 for value in seen.values()
    )


def test_tfidf_fit_consumes_documents_without_keeping_texts():
    analyzer = TfIdfAnalyzer()
    analyzer.fit(([f"token{index}"] * 1000 for index in range(50)))

    assert analyzer.document_count == 50
    assert "_texts" not in analyzer.__dict__
    assert all(isinstance(term, tuple) for term in analyzer._document_frequency)


def test_corpus_reader_is_streaming_and_detects_duplicates(tmp_path: Path):
    path = tmp_path / "pairs.jsonl"
    pair = make_pair()
    path.write_text(
        pair.model_dump_json() + "\n" + pair.model_dump_json() + "\n",
        encoding="utf-8",
    )

    iterator = read_pairs(path)
    assert hasattr(iterator, "__next__")
    with pytest.raises(CorpusError, match="duplicate pair_id"):
        list(iterator)


def test_corpus_reader_reports_invalid_line(tmp_path: Path):
    path = tmp_path / "pairs.jsonl"
    path.write_text("{broken\n", encoding="utf-8")

    with pytest.raises(CorpusError) as exc_info:
        list(read_pairs(path))

    assert exc_info.value.line == 1


def test_iter_submissions_rejects_conflicting_content():
    first = make_pair()
    second = make_pair(pair_id="pair-2", code_2=CODE_B)

    with pytest.raises(CorpusError, match="different content"):
        list(iter_submissions([first, second]))


def test_split_families_are_disjoint():
    pairs = generate_corpus()
    train, test = split_families(pairs)

    assert train
    assert test
    assert train.isdisjoint(test)


def test_generated_corpus_has_required_coverage():
    pairs = generate_corpus()
    submissions = list(iter_submissions(pairs))

    assert len(pairs) >= 40
    assert len(submissions) >= 30
    assert sum(1 for pair in pairs if pair.template_only) >= 5
    assert any(pair.derivation_relation for pair in pairs)
    assert any(not pair.derivation_relation for pair in pairs)
    assert len({pair.pair_id for pair in pairs}) == len(pairs)
    assert len({item.submission_id for item in submissions}) == len(submissions)
    assert all(pair.split in {"train", "test"} for pair in pairs)


def test_write_corpus_roundtrip(tmp_path: Path):
    path = tmp_path / "corpus.jsonl"
    count = write_corpus(path)
    loaded = list(read_pairs(path))

    assert count == len(loaded) == 53
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["pair_id"]


def test_generated_corpus_has_same_student_pairs():
    pairs = generate_corpus()
    same_student = [
        pair for pair in pairs if pair.student_id_1 == pair.student_id_2
    ]

    assert len(same_student) == 3
    for pair in same_student:
        score = build_pair_score(pair, TokenAnalyzer(ALLOWED))
        assert score.score is None
        assert score.undefined_reason == "same_student_versions"


def test_generated_corpus_has_no_cross_split_content_overlap():
    pairs = generate_corpus()

    check_no_content_overlap(pairs)


def test_content_overlap_check_rejects_shared_code():
    first = make_pair()
    second = make_pair(
        pair_id="pair-2",
        submission_id_1="s3",
        submission_id_2="s4",
        student_id_1="st3",
        student_id_2="st4",
        family_id="test-F99",
    )

    with pytest.raises(CorpusError, match="content overlaps"):
        check_no_content_overlap([first, second])


def test_tokenize_code_returns_features_for_empty_code():
    features = tokenize_code("", ALLOWED)

    assert features.tokens == ()
    assert features.error is None
    assert features.line_count == 0
