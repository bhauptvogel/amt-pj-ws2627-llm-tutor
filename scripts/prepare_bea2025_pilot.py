"""CLI for reproducible MRBench pilot preparation."""

import argparse
from pathlib import Path

from llmtutor.tasks.bea2025_preparation import prepare_pilot


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/pilot/bea2025_pilot20.json"),
    )
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    prepare_pilot(
        source=args.source,
        output=args.output,
        sample_size=args.sample_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
