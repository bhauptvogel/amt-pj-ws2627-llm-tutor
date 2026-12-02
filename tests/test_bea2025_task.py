"""The BEA 2025 task: one conversation per item, judge fields kept out of the prompt."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from llmtutor.config import ConfigError, Dataset
from llmtutor.tasks.bea2025 import SYSTEM_PROMPT
from llmtutor.tasks.bea2025_task import REFERENCE_FIELDS, BEA2025Task

CONVERSATIONS = [
    {
        "conversation_id": "conv-1",
        "conversation_history": "Tutor: What is 2 + 2?\nStudent: 5",
        "tutor_responses": {
            "Expert": {
                "response": "Can you count the objects again?",
                "annotation": {
                    "Mistake_Identification": "Yes",
                    "Mistake_Location": "Yes",
                    "Providing_Guidance": "Yes",
                    "Actionability": "Yes",
                },
            }
        },
    },
    {
        "conversation_id": "conv-2",
        "conversation_history": "Tutor: What is 3 * 4?\nStudent: 7",
        "tutor_responses": {
            "Expert": {
                "response": "Which operation does the sign ask for?",
                "annotation": {
                    "Mistake_Identification": "To some extent",
                    "Mistake_Location": "No",
                    "Providing_Guidance": "Yes",
                    "Actionability": "Yes",
                },
            }
        },
    },
]

REFERENCE = {
    "item_id": "fb-mrbench-dev-000",
    "source_index": 0,
    "reference_status": "pending_independent_review",
    "question": "How many apples are left?",
    "student_answer": "5",
    "hidden_solution": "2 + 2 is 4.",
    "final_answer": "4",
    "error_note": "The student added instead of subtracting.",
}


def dataset(tmp_path: Path) -> Dataset:
    raw = json.dumps(CONVERSATIONS).encode("utf-8")
    return Dataset(
        path=tmp_path / "mrbench.json",
        raw=raw,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def references(tmp_path: Path, source: Dataset) -> Path:
    path = tmp_path / "references_v1.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "dataset": "MRBench BEA 2025 development set",
                "source_sha256": source.sha256,
                "references": {"conv-1": REFERENCE},
            }
        ),
        encoding="utf-8",
    )
    return path


def test_items_use_the_reference_id_when_reviewed(tmp_path: Path) -> None:
    source = dataset(tmp_path)
    task = BEA2025Task.from_dataset({"references": str(references(tmp_path, source))}, source)

    assert [item.item_id for item in task.items()] == ["fb-mrbench-dev-000", "conv-2"]


def test_messages_never_carry_reference_fields(tmp_path: Path) -> None:
    source = dataset(tmp_path)
    task = BEA2025Task.from_dataset({"references": str(references(tmp_path, source))}, source)
    item = task.items()[0]

    messages = task.messages(item)
    prompt = "\n".join(message.content for message in messages)

    assert messages[0].content == SYSTEM_PROMPT
    assert messages[1].content == CONVERSATIONS[0]["conversation_history"]
    assert REFERENCE["final_answer"] not in prompt
    assert REFERENCE["hidden_solution"] not in prompt
    assert REFERENCE["error_note"] not in prompt
    assert "Mistake_Identification" not in prompt


def test_record_carries_the_enriched_item_fields(tmp_path: Path) -> None:
    source = dataset(tmp_path)
    task = BEA2025Task.from_dataset({"references": str(references(tmp_path, source))}, source)
    item = task.items()[0]

    record = task.record(item, "qwen3:8b", "Try multiplying first.")

    assert record == {
        "item_id": "fb-mrbench-dev-000",
        "task": "feedback",
        "tutor_model": "qwen3:8b",
        "tutor_response": "Try multiplying first.",
        "item": {
            **{field: REFERENCE[field] for field in REFERENCE_FIELDS},
            "dialogue_context": CONVERSATIONS[0]["conversation_history"],
        },
    }


def test_record_without_references_carries_only_the_dialogue(tmp_path: Path) -> None:
    task = BEA2025Task.from_dataset({}, dataset(tmp_path))
    item = task.items()[1]

    record = task.record(item, "qwen3:8b", "Check the sum.")

    assert record["item"] == {
        "dialogue_context": CONVERSATIONS[1]["conversation_history"],
    }


def test_a_reference_file_for_another_dataset_is_refused(tmp_path: Path) -> None:
    source = dataset(tmp_path)
    other = Dataset(path=source.path, raw=b"[]", sha256=hashlib.sha256(b"[]").hexdigest())

    with pytest.raises(ConfigError, match="source_sha256 does not match"):
        BEA2025Task.from_dataset({"references": str(references(tmp_path, other))}, source)


def test_unknown_settings_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="unknown setting"):
        BEA2025Task.from_dataset({"reference": "x"}, dataset(tmp_path))


def test_a_reference_missing_a_field_is_refused(tmp_path: Path) -> None:
    source = dataset(tmp_path)
    path = references(tmp_path, source)
    document = json.loads(path.read_text(encoding="utf-8"))
    del document["references"]["conv-1"]["final_answer"]
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ConfigError, match="missing or invalid final_answer"):
        BEA2025Task.from_dataset({"references": str(path)}, source)
