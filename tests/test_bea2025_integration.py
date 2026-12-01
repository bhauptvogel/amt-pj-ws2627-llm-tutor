"""Tests for the educational integration with the shared judge."""

import hashlib
import json

import pytest

from llmtutor.evaluation.responses import load_responses
from llmtutor.tasks.bea2025_integration import (
    build_records,
    export_records,
)


@pytest.fixture
def dataset(tmp_path):
    """Create an entirely synthetic MRBench-style dataset."""

    source = tmp_path / "source.json"

    labels = {
        "Mistake_Identification": "Yes",
        "Mistake_Location": "Yes",
        "Providing_Guidance": "Yes",
        "Actionability": "Yes",
    }

    raw = [
        {
            "conversation_id": "synthetic-001",
            "conversation_history": ("Tutor: What is 4 squared?\nStudent: 8"),
            "tutor_responses": {
                "synthetic-tutor-a": {
                    "response": (
                        "Squaring means multiplying a number "
                        "by itself. What multiplication "
                        "would you use here?"
                    ),
                    "annotation": labels,
                },
                "synthetic-tutor-b": {
                    "response": "Try again.",
                    "annotation": {key: "No" for key in labels},
                },
            },
        },
    ]

    source.write_text(
        json.dumps(raw),
        encoding="utf-8",
    )

    references = tmp_path / "references.json"

    document = {
        "version": 1,
        "dataset": "Synthetic test fixture",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "references": {
            "synthetic-001": {
                "item_id": "fb-test-001",
                "source_index": 0,
                "reference_status": ("pending_independent_review"),
                "question": "What is 4 squared?",
                "student_answer": "8",
                "hidden_solution": "4 * 4 = 16",
                "final_answer": "16",
                "error_note": ("The student confuses squaring with multiplying by two."),
            },
        },
    }

    references.write_text(
        json.dumps(document),
        encoding="utf-8",
    )

    return source, references, document


def test_record_counts(dataset):
    source, references, _ = dataset
    records = build_records(source, references)

    assert len(records["items_v1.jsonl"]) == 1
    assert len(records["responses_v1.jsonl"]) == 2
    assert len(records["annotations_v1.jsonl"]) == 2
    assert len(records["provenance_v1.jsonl"]) == 1


def test_preserves_conversation(dataset):
    source, references, _ = dataset
    records = build_records(source, references)

    item = records["items_v1.jsonl"][0]

    assert item["dialogue_context"] == ("Tutor: What is 4 squared?\nStudent: 8")
    assert item["final_answer"] == "16"


def test_preserves_annotations(dataset):
    source, references, _ = dataset
    records = build_records(source, references)

    annotations = records["annotations_v1.jsonl"]

    assert annotations[0]["tutor_model"] == ("synthetic-tutor-a")
    assert annotations[0]["annotations"]["Mistake_Identification"] == "Yes"

    assert annotations[1]["annotations"]["Mistake_Identification"] == "No"


def test_preserves_provenance(dataset):
    source, references, _ = dataset
    records = build_records(source, references)

    origin = records["provenance_v1.jsonl"][0]

    assert origin["conversation_id"] == "synthetic-001"
    assert origin["source_index"] == 0
    assert origin["reference_status"] == ("pending_independent_review")


def test_shared_response_loader(dataset, tmp_path):
    source, references, _ = dataset
    records = build_records(source, references)

    output = tmp_path / "export"
    export_records(records, output)

    loaded = load_responses(output / "responses_v1.jsonl")

    assert len(loaded.responses) == 2

    required = {
        "question",
        "student_answer",
        "dialogue_context",
        "hidden_solution",
        "final_answer",
        "error_note",
        "tutor_response",
    }

    for response in loaded.responses:
        assert required <= response.values().keys()


def test_reproducible_export(dataset, tmp_path):
    source, references, _ = dataset

    first = tmp_path / "first"
    second = tmp_path / "second"

    export_records(build_records(source, references), first)

    export_records(build_records(source, references), second)

    for path in first.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()


def test_prevents_overwriting(dataset, tmp_path):
    source, references, _ = dataset

    records = build_records(source, references)
    output = tmp_path / "export"

    export_records(records, output)

    with pytest.raises(FileExistsError):
        export_records(records, output)


def test_rejects_source_hash_mismatch(dataset):
    source, references, document = dataset

    document["source_sha256"] = "invalid"

    references.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="SHA-256"):
        build_records(source, references)


def test_rejects_missing_reference_field(dataset):
    source, references, document = dataset

    del document["references"]["synthetic-001"]["final_answer"]

    references.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="final_answer"):
        build_records(source, references)


def test_rejects_unknown_conversation(dataset):
    source, references, document = dataset

    document["references"]["unknown"] = document["references"].pop("synthetic-001")

    references.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="Unknown conversation"):
        build_records(source, references)


def test_rejects_wrong_source_index(dataset):
    source, references, document = dataset

    document["references"]["synthetic-001"]["source_index"] = 99

    references.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="Source index mismatch"):
        build_records(source, references)


def test_rejects_invalid_review_status(dataset):
    source, references, document = dataset

    document["references"]["synthetic-001"]["reference_status"] = "unknown"

    references.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="Invalid review status"):
        build_records(source, references)


def test_rejects_unknown_reference_version(dataset):
    source, references, document = dataset

    document["version"] = 99

    references.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="Unsupported reference"):
        build_records(source, references)
