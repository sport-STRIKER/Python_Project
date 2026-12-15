#!/usr/bin/env bash
# One-command verification for the lab 1 project.
# Usage: ./scripts/verify.sh
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
    PY=$(command -v python3)
    echo "WARNING: .venv not found, falling back to $PY"
    echo "         If imports fail, run: python3 -m venv .venv && source .venv/bin/activate && pip install -e '.[dev]'"
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

step() {
    printf '\n== %s ==\n' "$1"
}

step "Package import"
"$PY" -c 'import lab1; print("lab1 from:", lab1.__file__)'

step "Unit tests"
"$PY" -m pytest

step "Coverage"
"$PY" -m pytest --cov --cov-report=term-missing

step "CLI: valid corpus"
"$PY" -m lab1 import data/submissions.jsonl > "$tmp/valid.json"
"$PY" - "$tmp/valid.json" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
assert report["accepted"], "expected accepted submissions"
assert not report["errors"], report["errors"]
assert not report["duplicate"], report["duplicate"]
print(f"accepted={len(report['accepted'])} duplicate=0 errors=0")
PY

step "CLI: invalid corpus"
"$PY" -m lab1 import data/invalid_submissions.jsonl > "$tmp/invalid.json"
"$PY" - "$tmp/invalid.json" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
assert report["accepted"], "expected one accepted record"
assert report["duplicate"], "expected one duplicate record"
assert report["errors"], "expected line-level errors"
fields = {"line", "code", "field", "message"}
assert all(set(error) == fields for error in report["errors"])
print(
    f"accepted={len(report['accepted'])} "
    f"duplicate={len(report['duplicate'])} "
    f"errors={len(report['errors'])}"
)
PY

step "CLI: manifest"
"$PY" -m lab1 import data/submissions.jsonl \
    --manifest "$tmp/manifest.json" \
    --processing-version lab1-v1 \
    --manifest-version 1.0 > /dev/null
"$PY" - "$tmp/manifest.json" <<'PY'
import json
import sys

manifest = json.load(open(sys.argv[1], encoding="utf-8"))
assert manifest["manifest_version"] == "1.0"
assert manifest["processing_version"] == "lab1-v1"
assert manifest["entries"], "expected manifest entries"
print(f"entries={len(manifest['entries'])}")
PY

step "AI/MLOps functionality demo"
"$PY" scripts/demo_ai_mlops.py > "$tmp/demo.log"
grep -E 'All checks passed|PASS checks' "$tmp/demo.log"
echo "PASS checks: $(grep -c '^  PASS' "$tmp/demo.log")"

printf '\nAll checks passed.\n'
