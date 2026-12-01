"""Prepare MRBench records for the shared feedback judge."""

import argparse
from pathlib import Path

from llmtutor.evaluation.responses import load_responses
from llmtutor.tasks.bea2025_integration import (
    build_records,
    export_records,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Original MRBench development dataset",
    )

    parser.add_argument(
        "--references",
        type=Path,
        required=True,
        help="Versioned reference annotations",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for JSONL files",
    )

    args = parser.parse_args()

    records = build_records(
        args.source,
        args.references,
    )

    counts = export_records(
        records,
        args.output,
    )

    for filename, count in counts.items():
        print(f"{filename}: {count} records")

    validated = load_responses(args.output / "responses_v1.jsonl")

    print("\n=== VALIDATION ===")
    print("Loaded responses:", len(validated.responses))
    print("SHA-256:", validated.sha256)
    print("Response input contract: PASS")

    pending = sum(
        record["reference_status"] != "reviewed" for record in records["provenance_v1.jsonl"]
    )

    print("References pending review:", pending)
    print("Output:", args.output)


if __name__ == "__main__":
    main()
