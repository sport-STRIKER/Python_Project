#!/usr/bin/env python3
"""Запускает полный эксперимент ЛР2 и профилирование."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lab2.profiling import profile_scaling, write_profile  # noqa: E402
from lab2.tracking import run_and_log_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=ROOT / "data" / "corpus.jsonl")
    parser.add_argument(
        "--artifacts", type=Path, default=ROOT / "artifacts" / "lab2"
    )
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument(
        "--quick-profile", action="store_true", help="small sizes for a smoke run"
    )
    args = parser.parse_args()

    logged = run_and_log_path(
        args.corpus,
        args.artifacts,
        seed=args.seed,
        use_mlflow=not args.no_mlflow,
    )
    result = logged.result
    summary = {
        "fingerprint": result.fingerprint,
        "config_hash": result.config_hash,
        "config": result.config,
        "threshold": result.threshold,
        "train_pairs": len(result.train_pair_ids),
        "test_pairs": len(result.test_pair_ids),
        "baseline_test": result.baseline_test.as_dict(),
        "model_test": result.model_test.as_dict(),
        "error_cases": len(result.error_cases),
        "review_required_count": result.review_required_count,
    }
    run_meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tracker": logged.tracker_kind,
        "run_name": logged.run_name,
        "no_mlflow": args.no_mlflow,
        "skip_profile": args.skip_profile,
        "quick_profile": args.quick_profile,
        "profile_path": None,
    }

    if not args.skip_profile:
        sizes = (10, 50, 100) if args.quick_profile else (100, 1000, 5000)
        report = profile_scaling(sizes=sizes, repeats=3, seed=args.seed)
        profile_path = write_profile(report, args.artifacts / "profile.json")
        try:
            run_meta["profile_path"] = str(profile_path.relative_to(ROOT))
        except ValueError:
            run_meta["profile_path"] = str(profile_path)

    summary_path = args.artifacts / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    run_meta_path = args.artifacts / "run_meta.json"
    run_meta_path.write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {summary_path}")
    print(f"wrote {run_meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
