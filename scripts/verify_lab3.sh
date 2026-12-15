#!/usr/bin/env bash
# One-command verification for Lab 3.
# Usage: ./scripts/verify_lab3.sh
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
    echo "ERROR: $PY not found; create a Python >=3.11 venv (see README)." >&2
    exit 2
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

step() {
    printf '\n== %s ==\n' "$1"
}

step "Lab 3 tests"
"$PY" -m pytest -q \
    tests/test_lab3_stage_a.py \
    tests/test_lab3_stage_b.py \
    tests/test_lab3_http.py \
    tests/test_lab3_measurements.py \
    tests/test_lab3_runs.py

step "CLI end-to-end with a fresh SQLite database"
cat > "$tmp/submission.json" <<'JSON'
{
  "submission_id": "verify-1",
  "assignment_id": "lab1-python-core",
  "content": {
    "text": "Line one.\n\nLine three.",
    "code": "def solve(data):\n    result = []\n    return result"
  },
  "ai_declaration": {"used": true, "tools": ["test"], "details": "verify"}
}
JSON
"$PY" -m lab3 submit --file "$tmp/submission.json" \
    --student-id student-1 --db "$tmp/lab3.db" > "$tmp/submit.json"
"$PY" -m lab3 analyze --submission-id verify-1 \
    --db "$tmp/lab3.db" > "$tmp/analyze.json"
"$PY" - "$tmp/analyze.json" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
assert payload["job"]["status"] == "succeeded", payload
assert payload["report"]["analyzer_id"] == "model-stub", payload
print("job status:", payload["job"]["status"])
PY
"$PY" -m lab3 report --submission-id verify-1 \
    --db "$tmp/lab3.db" > "$tmp/report.json"
"$PY" - "$tmp/report.json" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
assert len(payload["reports"]) == 1, payload
assert payload["reports"][0]["submission_id"] == "verify-1"
print("reports:", len(payload["reports"]))
PY

step "Benchmark"
"$PY" -m lab3 benchmark --jobs 20 --delay 0.05 --repeats 1 \
    --output "$tmp/measurements.json" > "$tmp/benchmark.out"
"$PY" - "$tmp/measurements.json" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
assert payload["rows"], payload
assert all(row["errors"] == 0 for row in payload["rows"]), payload
print("modes:", ", ".join(row["mode"] for row in payload["rows"]))
PY

printf '\nLab 3 checks passed.\n'
