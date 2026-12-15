"""Профилирование обработки пар: wall time, Python heap и RSS."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .corpus import PairRecord
from .generator import ALLOWED_TEMPLATES, ASSIGNMENT_ID, BASE_SOLUTIONS, CORPUS_SEED
from .pairs import build_pair_score
from .tfidf import TfIdfAnalyzer
from .tokenizer import TokenAnalyzer


@dataclass(frozen=True)
class ProfileRow:
    records: int
    runs: int
    median_wall_s: float
    median_python_heap_mb: float
    median_baseline_rss_mb: float
    median_peak_rss_mb: float
    median_delta_rss_mb: float
    wall_runs_s: tuple[float, ...]
    python_heap_runs_mb: tuple[float, ...]
    baseline_rss_runs_mb: tuple[float, ...]
    rss_runs_mb: tuple[float, ...]
    delta_rss_runs_mb: tuple[float, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "records": self.records,
            "runs": self.runs,
            "median_wall_s": self.median_wall_s,
            "median_python_heap_mb": self.median_python_heap_mb,
            "median_baseline_rss_mb": self.median_baseline_rss_mb,
            "median_peak_rss_mb": self.median_peak_rss_mb,
            "median_delta_rss_mb": self.median_delta_rss_mb,
            "wall_runs_s": list(self.wall_runs_s),
            "python_heap_runs_mb": list(self.python_heap_runs_mb),
            "baseline_rss_runs_mb": list(self.baseline_rss_runs_mb),
            "rss_runs_mb": list(self.rss_runs_mb),
            "delta_rss_runs_mb": list(self.delta_rss_runs_mb),
        }


@dataclass(frozen=True)
class ProfileReport:
    seed: int
    sizes: tuple[int, ...]
    repeats: int
    rows: tuple[ProfileRow, ...]
    environment: Mapping[str, str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "sizes": list(self.sizes),
            "repeats": self.repeats,
            "rows": [row.as_dict() for row in self.rows],
            "environment": dict(self.environment),
        }


def synthetic_pairs(count: int, *, seed: int = CORPUS_SEED) -> list[PairRecord]:
    """Синтетические пары только для нагрузки, не для оценки качества."""

    codes = list(BASE_SOLUTIONS.values())
    pairs: list[PairRecord] = []
    for index in range(count):
        left_text, left_code = codes[index % len(codes)]
        right_text, right_code = codes[(index + 1) % len(codes)]
        pairs.append(
            PairRecord(
                pair_id=f"synthetic-{index}",
                submission_id_1=f"synthetic-{index}-a",
                submission_id_2=f"synthetic-{index}-b",
                student_id_1=f"synthetic-student-{index}-a",
                student_id_2=f"synthetic-student-{index}-b",
                assignment_id=ASSIGNMENT_ID,
                family_id=f"train-SYN-{index:05d}",
                derivation_relation=index % 2 == 0,
                template_only=False,
                code_1=left_code,
                code_2=right_code,
                text_1=left_text,
                text_2=right_text,
            )
        )
    return pairs


def _profile_tfidf(analyzer: TokenAnalyzer) -> TfIdfAnalyzer:
    codes = [code for _, code in BASE_SOLUTIONS.values()]
    return TfIdfAnalyzer().fit(
        analyzer.features(code).tfidf_tokens for code in codes
    )


def _max_rss_mib() -> float:
    # Linux: ru_maxrss в KiB. Это high-water mark процесса, не сбрасывается.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _current_rss_mib() -> float:
    """Текущий RSS процесса через /proc/self/status (Linux)."""

    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return _max_rss_mib()


def profile_once(
    pairs: Sequence[PairRecord],
    analyzer: TokenAnalyzer,
    tfidf: TfIdfAnalyzer,
) -> tuple[float, float, float]:
    """Возвращает wall time, Python heap peak и сэмплированный peak RSS."""

    rss_peak = _current_rss_mib()
    tracemalloc.start()
    started = time.perf_counter()
    for index, pair in enumerate(pairs):
        build_pair_score(pair, analyzer, tfidf)
        if index % 50 == 0:
            rss_peak = max(rss_peak, _current_rss_mib())
    wall = time.perf_counter() - started
    _, heap_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_peak = max(rss_peak, _current_rss_mib())
    return wall, heap_peak / (1024 * 1024), rss_peak


def _worker_payload(size: int, seed: int) -> dict[str, float]:
    baseline = _current_rss_mib()
    pairs = synthetic_pairs(size, seed=seed)
    analyzer = TokenAnalyzer(ALLOWED_TEMPLATES)
    tfidf = _profile_tfidf(analyzer)
    wall, heap, rss = profile_once(pairs, analyzer, tfidf)
    return {
        "wall": wall,
        "heap": heap,
        "baseline": baseline,
        "rss": rss,
        "delta": max(0.0, rss - baseline),
    }


def _worker_command(size: int, seed: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "lab2.profiling",
        "--worker",
        str(size),
        "--seed",
        str(seed),
    ]


def _run_worker(size: int, seed: int) -> dict[str, float]:
    env = os.environ.copy()
    src = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    process = subprocess.run(
        _worker_command(size, seed),
        capture_output=True,
        text=True,
        check=False,
        env=env,
        cwd=Path(__file__).resolve().parents[2],
    )
    if process.returncode != 0:
        raise RuntimeError(
            f"profiling worker failed for size={size}: {process.stderr.strip()}"
        )
    return json.loads(process.stdout.strip().splitlines()[-1])


def environment_info(*, seed: int) -> dict[str, str]:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "seed": str(seed),
    }
    try:
        import sklearn

        info["scikit_learn"] = sklearn.__version__
    except ImportError:
        info["scikit_learn"] = "missing"
    try:
        import mlflow

        info["mlflow"] = mlflow.__version__
    except ImportError:
        info["mlflow"] = "missing"
    return info


def profile_scaling(
    *,
    sizes: Sequence[int] = (100, 1000, 5000),
    repeats: int = 3,
    seed: int = CORPUS_SEED,
) -> ProfileReport:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if any(size < 1 for size in sizes):
        raise ValueError("sizes must be positive")

    rows: list[ProfileRow] = []
    for size in sizes:
        walls: list[float] = []
        heaps: list[float] = []
        baselines: list[float] = []
        rss_values: list[float] = []
        deltas: list[float] = []
        for _ in range(repeats):
            payload = _run_worker(size, seed)
            walls.append(payload["wall"])
            heaps.append(payload["heap"])
            baselines.append(payload["baseline"])
            rss_values.append(payload["rss"])
            deltas.append(payload["delta"])
        rows.append(
            ProfileRow(
                records=size,
                runs=repeats,
                median_wall_s=statistics.median(walls),
                median_python_heap_mb=statistics.median(heaps),
                median_baseline_rss_mb=statistics.median(baselines),
                median_peak_rss_mb=statistics.median(rss_values),
                median_delta_rss_mb=statistics.median(deltas),
                wall_runs_s=tuple(walls),
                python_heap_runs_mb=tuple(heaps),
                baseline_rss_runs_mb=tuple(baselines),
                rss_runs_mb=tuple(rss_values),
                delta_rss_runs_mb=tuple(deltas),
            )
        )
    return ProfileReport(
        seed=seed,
        sizes=tuple(sizes),
        repeats=repeats,
        rows=tuple(rows),
        environment=environment_info(seed=seed),
    )


def write_profile(report: ProfileReport, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report.as_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lab2.profiling")
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--seed", type=int, default=CORPUS_SEED)
    args = parser.parse_args(argv)
    if args.worker is None:
        parser.error("--worker is required")
    print(json.dumps(_worker_payload(args.worker, args.seed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
