from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
import warnings
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab1.cli import main

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "lab1", *args],
        cwd=cwd or ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_import_report(valid_payload, write_jsonl):
    conflict = deepcopy(valid_payload)
    conflict["content"]["text"] = "conflicting content"
    path = write_jsonl([valid_payload, valid_payload, conflict, "{broken"])

    result = _run_cli("import", str(path))

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert len(payload["accepted"]) == 1
    assert len(payload["duplicate"]) == 1
    assert len(payload["errors"]) == 2
    assert payload["errors"][0]["line"] == 3
    assert payload["errors"][0]["code"] == "submission_conflict"
    assert payload["errors"][1]["line"] == 4
    assert payload["errors"][1]["code"] == "submission_format_error"


def test_cli_writes_manifest(valid_payload, write_jsonl, tmp_path):
    path = write_jsonl([valid_payload])
    manifest_path = tmp_path / "manifest.json"

    result = _run_cli(
        "import",
        str(path),
        "--manifest",
        str(manifest_path),
        "--processing-version",
        "lab1-test",
    )

    assert result.returncode == 0
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["processing_version"] == "lab1-test"
    assert manifest["source_file"] == str(path)
    assert len(manifest["entries"]) == 1
    assert len(manifest["entries"][0]["content_hash"]) == 64
    assert manifest["entries"][0]["processing_version"] == "lab1-test"


def test_cli_writes_corpus(tmp_path):
    corpus_path = tmp_path / "nested" / "corpus.jsonl"

    assert (
        main(
            [
                "import",
                str(ROOT / "data" / "submissions.jsonl"),
                "--corpus",
                str(corpus_path),
                "--processing-version",
                "corpus-test",
            ]
        )
        == 0
    )

    lines = corpus_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    records = [json.loads(line) for line in lines]
    assert len({record["submission_id"] for record in records}) == 3
    for record in records:
        assert record["label"] is None
        assert record["features"] == {}
        assert record["processing_version"] == "corpus-test"
        assert isinstance(record["ai_declaration"], dict)
        assert record["text"]
        assert record["code"]


def test_corpus_record_serialization_without_declaration():
    from datetime import datetime, timezone

    from lab1.cli import _corpus_record_to_dict
    from lab1.corpus import CorpusRecord

    record = CorpusRecord(
        submission_id="s",
        assignment_id="a",
        student_id="st",
        submitted_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        text="text",
        code="code",
    )

    assert _corpus_record_to_dict(record)["ai_declaration"] is None


def test_cli_missing_file(tmp_path):
    result = _run_cli("import", str(tmp_path / "missing.jsonl"))

    assert result.returncode == 2
    assert "file not found" in result.stderr.lower()


def test_cli_help():
    result = _run_cli("--help")

    assert result.returncode == 0
    assert "import" in result.stdout


def test_cli_main_direct(valid_payload, write_jsonl, capsys):
    path = write_jsonl([valid_payload])

    assert main(["import", str(path)]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert len(payload["accepted"]) == 1


def test_cli_main_direct_missing_file(tmp_path, capsys):
    assert main(["import", str(tmp_path / "missing.jsonl")]) == 2

    assert "file not found" in capsys.readouterr().err.lower()


def test_cli_main_direct_writes_manifest(valid_payload, write_jsonl, tmp_path, capsys):
    path = write_jsonl([valid_payload])
    manifest_path = tmp_path / "nested" / "manifest.json"

    assert (
        main(
            [
                "import",
                str(path),
                "--manifest",
                str(manifest_path),
                "--processing-version",
                "lab1-test",
                "--manifest-version",
                "2.0",
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(payload["accepted"]) == 1
    assert manifest["manifest_version"] == "2.0"
    assert manifest["processing_version"] == "lab1-test"
    assert manifest["source_file"] == str(path)
    assert len(manifest["entries"]) == 1


def test_cli_main_direct_oserror(tmp_path, capsys):
    # Path.open() on a directory raises IsADirectoryError (an OSError).
    assert main(["import", str(tmp_path)]) == 2

    assert "error:" in capsys.readouterr().err.lower()


def test_cli_module_entry_point(valid_payload, write_jsonl, monkeypatch, capsys):
    path = write_jsonl([valid_payload])
    monkeypatch.setattr(sys, "argv", ["lab1", "import", str(path)])

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("lab1.__main__", run_name="__main__")

    assert exc_info.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["accepted"]) == 1


def test_cli_main_unknown_command(monkeypatch):
    import lab1.cli as cli_module

    class FakeParser:
        def parse_args(self, argv):
            return SimpleNamespace(command="unknown")

        def error(self, message):
            raise SystemExit(2)

    monkeypatch.setattr(cli_module, "build_arg_parser", lambda: FakeParser())

    with pytest.raises(SystemExit) as exc_info:
        cli_module.main(["whatever"])

    assert exc_info.value.code == 2


def test_cli_module_can_run_as_main(valid_payload, write_jsonl, monkeypatch, capsys):
    path = write_jsonl([valid_payload])
    monkeypatch.setattr(sys, "argv", ["cli", "import", str(path)])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_module("lab1.cli", run_name="__main__")

    assert exc_info.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["accepted"]) == 1


def test_main_module_import_does_not_execute_cli(monkeypatch):
    namespace = runpy.run_module("lab1.__main__")

    assert "main" in namespace


def test_cli_import_survives_invalid_utf8_line(valid_payload, tmp_path, capsys):
    path = tmp_path / "bad_bytes.jsonl"
    good = json.dumps(valid_payload, ensure_ascii=False).encode("utf-8")
    path.write_bytes(good + b"\n" + b"\xff\xfe{broken\n" + good + b"\n")

    assert main(["import", str(path)]) == 0

    report = json.loads(capsys.readouterr().out)
    assert len(report["accepted"]) == 1
    assert len(report["duplicate"]) == 1
    assert report["errors"][0]["line"] == 2
    assert report["errors"][0]["code"] == "submission_format_error"
