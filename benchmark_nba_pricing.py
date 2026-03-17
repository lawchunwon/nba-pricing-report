#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

from pricing.benchmark import generate_benchmark_review_artifacts
from pricing.constants import DEFAULT_OUTPUT_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the frozen 2026-03-10 to 2026-03-13 NBA benchmark review.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    artifacts, warnings = generate_benchmark_review_artifacts(args.output_dir)
    for warning in warnings:
        print(f"Warning: {warning}")
    if artifacts is None:
        print("Benchmark artifacts were not generated.")
        return 1
    csv_path, json_path, report_path = artifacts
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
