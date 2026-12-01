"""Convert enriched MRBench examples to shared evaluation records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from llmtutor.tasks.bea2025 import load_bea2025

REFERENCE_FIELDS = (
    "question",
    "student_answer",
    "hidden_solution",
    "final_answer",
    "error_note",
)

REVIEW_STATUSES = {
    "pending_independent_review",
    "reviewed",
}


def build_records(
    source: Path,
    references_path: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Build evaluation records without writing any files."""
    document = json.loads(references_path.read_text(encoding="utf-8"))

    if document.get("version") != 1:
        raise ValueError("Unsupported reference format version")

    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()

    if document.get("source_sha256") != source_hash:
        raise ValueError("Dataset SHA-256 mismatch")

    references = document.get("references")

    if not isinstance(references, dict) or not references:
        raise ValueError("No reference annotations found")

    examples = load_bea2025(source)

    examples_by_id = {
        example.conversation_id: (index, example) for index, example in enumerate(examples)
    }

    items = []
    responses = []
    annotations = []
    provenance = []

    seen_ids = set()

    for conversation_id, reference in references.items():
        if conversation_id not in examples_by_id:
            raise ValueError(f"Unknown conversation: {conversation_id}")

        index, example = examples_by_id[conversation_id]

        if reference.get("source_index") != index:
            raise ValueError(f"Source index mismatch: {conversation_id}")

        item_id = reference.get("item_id")

        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("Missing or invalid item_id")

        if item_id in seen_ids:
            raise ValueError(f"Duplicate item_id: {item_id}")

        seen_ids.add(item_id)

        status = reference.get("reference_status")

        if status not in REVIEW_STATUSES:
            raise ValueError(f"Invalid review status: {item_id}")

        item_fields = {}

        for field in REFERENCE_FIELDS:
            value = reference.get(field)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{item_id}: missing or invalid {field}")

            item_fields[field] = value

        item_fields["dialogue_context"] = example.conversation_history

        items.append(
            {
                "item_id": item_id,
                **item_fields,
            }
        )

        provenance.append(
            {
                "item_id": item_id,
                "source_index": index,
                "conversation_id": conversation_id,
                "reference_status": status,
                "source": document["dataset"],
            }
        )

        seen_tutors = set()

        for response in example.reference_responses:
            if response.tutor in seen_tutors:
                raise ValueError(f"{item_id}: duplicate tutor {response.tutor}")

            seen_tutors.add(response.tutor)

            responses.append(
                {
                    "item_id": item_id,
                    "task": "feedback",
                    "tutor_model": response.tutor,
                    "tutor_response": response.text,
                    "item": item_fields,
                }
            )

            annotations.append(
                {
                    "item_id": item_id,
                    "tutor_model": response.tutor,
                    "annotations": response.annotations,
                }
            )

    return {
        "items_v1.jsonl": items,
        "responses_v1.jsonl": responses,
        "annotations_v1.jsonl": annotations,
        "provenance_v1.jsonl": provenance,
    }


def export_records(
    records: dict[str, list[dict[str, Any]]],
    output: Path,
) -> dict[str, int]:
    """Write JSONL records without overwriting existing files."""
    output.mkdir(parents=True, exist_ok=True)

    for filename in records:
        if (output / filename).exists():
            raise FileExistsError(f"Refusing to overwrite {output / filename}")

    counts = {}

    for filename, rows in records.items():
        path = output / filename

        with path.open("x", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

        counts[filename] = len(rows)

    return counts
