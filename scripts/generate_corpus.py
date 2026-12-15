#!/usr/bin/env python3
"""Генерирует data/corpus.jsonl для ЛР2."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lab2.generator import corpus_summary, write_corpus  # noqa: E402


def main() -> int:
    output = ROOT / "data" / "corpus.jsonl"
    count = write_corpus(output)
    summary = corpus_summary(output)
    print(f"wrote {count} pairs to {output}")
    for key, value in summary.items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
