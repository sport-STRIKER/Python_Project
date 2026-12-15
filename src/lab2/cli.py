"""CLI ЛР2: оценка эксперимента и профилирование."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .generator import CORPUS_SEED, corpus_summary, write_corpus
from .profiling import profile_scaling, write_profile
from .tracking import run_and_log_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lab2",
        description="Similarity analysis and reproducible evaluation (Lab 2).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="generate data/corpus.jsonl")
    generate.add_argument(
        "--output",
        type=Path,
        default=Path("data/corpus.jsonl"),
    )
    generate.add_argument("--seed", type=int, default=CORPUS_SEED)

    evaluate = subparsers.add_parser(
        "evaluate", help="run the fixed train/test experiment"
    )
    evaluate.add_argument(
        "--corpus", type=Path, default=Path("data/corpus.jsonl")
    )
    evaluate.add_argument(
        "--artifacts", type=Path, default=Path("artifacts/lab2")
    )
    evaluate.add_argument("--seed", type=int, default=CORPUS_SEED)
    evaluate.add_argument("--no-mlflow", action="store_true")

    profile = subparsers.add_parser(
        "profile", help="measure wall time and peak memory"
    )
    profile.add_argument(
        "--output", type=Path, default=Path("artifacts/lab2/profile.json")
    )
    profile.add_argument(
        "--sizes", type=int, nargs="+", default=[100, 1000, 5000]
    )
    profile.add_argument("--repeats", type=int, default=3)
    profile.add_argument("--seed", type=int, default=CORPUS_SEED)

    summary = subparsers.add_parser("summary", help="print corpus summary")
    summary.add_argument(
        "--corpus", type=Path, default=Path("data/corpus.jsonl")
    )
    return parser


def run_evaluate(args: argparse.Namespace) -> int:
    logged = run_and_log_path(
        args.corpus,
        args.artifacts,
        seed=args.seed,
        use_mlflow=not args.no_mlflow,
    )
    result = logged.result
    payload = {
        "fingerprint": result.fingerprint,
        "threshold": result.threshold,
        "train_pairs": len(result.train_pair_ids),
        "test_pairs": len(result.test_pair_ids),
        "baseline_test": result.baseline_test.as_dict(),
        "model_test": result.model_test.as_dict(),
        "error_cases": len(result.error_cases),
        "review_required_count": result.review_required_count,
        "config_hash": result.config_hash,
        "tracker": logged.tracker_kind,
        "run_name": logged.run_name,
        "artifacts": {name: str(path) for name, path in logged.files.items()},
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def run_profile(args: argparse.Namespace) -> int:
    report = profile_scaling(
        sizes=args.sizes, repeats=args.repeats, seed=args.seed
    )
    output = write_profile(report, args.output)
    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    print(f"wrote {output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            count = write_corpus(args.output, seed=args.seed)
            print(json.dumps(corpus_summary(args.output), ensure_ascii=False, indent=2))
            print(f"wrote {count} pairs to {args.output}")
            return 0
        if args.command == "evaluate":
            return run_evaluate(args)
        if args.command == "profile":
            return run_profile(args)
        if args.command == "summary":
            print(json.dumps(corpus_summary(args.corpus), ensure_ascii=False, indent=2))
            return 0
    except FileNotFoundError as exc:
        print(f"error: file not found: {exc.filename}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
