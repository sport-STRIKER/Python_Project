#!/usr/bin/env bash
# Проверка ЛР2: тесты, корпус, эксперимент и профилирование.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
    PY=$(command -v python3)
fi

step() {
    printf '\n== %s ==\n' "$1"
}

step "Tests"
"$PY" -m pytest -p no:cacheprovider -o addopts="" -q

step "Coverage (lab2, 100%)"
"$PY" -m pytest --cov=src/lab2 --cov-report=term-missing \
    -p no:cacheprovider -o addopts="" -q

step "Corpus summary"
"$PY" -m lab2 summary --corpus data/corpus.jsonl

step "Experiment (local JSON tracking)"
"$PY" -m lab2 evaluate --corpus data/corpus.jsonl \
    --artifacts /tmp/lab2-verify --no-mlflow > /tmp/lab2-verify-evaluate.json
"$PY" - /tmp/lab2-verify-evaluate.json <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
assert payload["threshold"] <= 1.0
assert payload["baseline_test"]["total"] > 0
assert payload["model_test"]["total"] == payload["baseline_test"]["total"]
assert payload["error_cases"] >= 3
print(
    "baseline_f1=", payload["baseline_test"]["f1"],
    "model_f1=", payload["model_test"]["f1"],
    "errors=", payload["error_cases"],
)
PY

step "Profiling"
"$PY" -m lab2 profile --output /tmp/lab2-verify-profile.json \
    --sizes 100 1000 5000 --repeats 3 > /tmp/lab2-verify-profile.out
"$PY" - /tmp/lab2-verify-profile.json <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
assert [row["records"] for row in report["rows"]] == [100, 1000, 5000]
assert all(row["runs"] == 3 for row in report["rows"])
assert all(row["median_wall_s"] > 0 for row in report["rows"])
print("profile sizes:", [row["records"] for row in report["rows"]])
PY

echo
echo "All lab2 checks passed."
