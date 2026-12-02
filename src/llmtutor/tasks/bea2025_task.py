"""The BEA 2025 / MRBench conversations as a runnable task.

One conversation is one item: the tutor sees the dialogue and nothing else. Reference
solutions, final answers and error notes are judge-only and reach `record()` from an
optional reference file, never `messages()`.

The record follows the evaluation layer's response contract, so a dataset run writes the
`responses.jsonl` the feedback judge reads. Without references a record carries only the
dialogue, and the judge refuses it for the missing item fields.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from llmtutor.config import ConfigError
from llmtutor.evaluation.criteria import FEEDBACK
from llmtutor.tasks.bea2025 import SYSTEM_PROMPT, BEA2025Example, load_bea2025_bytes
from llmtutor.tasks.registry import register_task
from llmtutor.types import Item, Message

if TYPE_CHECKING:
    from llmtutor.config import Dataset

TASK_NAME = "bea2025"
PROMPT_ID = "bea2025-tutor"
PROMPT_VERSION = 1

SETTINGS = frozenset({"references"})
REFERENCE_FIELDS = (
    "question",
    "student_answer",
    "hidden_solution",
    "final_answer",
    "error_note",
)


@dataclass(frozen=True, slots=True)
class Conversation:
    """One MRBench conversation, with its enriched reference fields when reviewed."""

    item_id: str
    example: BEA2025Example
    reference: Mapping[str, str] | None


@register_task(TASK_NAME)
class BEA2025Task:
    """Poses each MRBench conversation and records the tutor's answer."""

    prompt_id = PROMPT_ID
    prompt_version = PROMPT_VERSION

    def __init__(self, conversations: tuple[Conversation, ...]) -> None:
        self._conversations = conversations
        self._by_id = {conversation.item_id: conversation for conversation in conversations}

    @classmethod
    def from_dataset(cls, entry: Mapping[str, Any], dataset: Dataset) -> BEA2025Task:
        unknown = sorted(set(entry) - SETTINGS)
        if unknown:
            raise ConfigError(f"unknown setting(s) for task {TASK_NAME!r}: {', '.join(unknown)}")

        examples = load_bea2025_bytes(dataset.raw)
        references = _load_references(entry.get("references"), dataset.sha256)

        conversations = []
        for example in examples:
            reference = references.get(example.conversation_id)
            if reference is None:
                conversations.append(
                    Conversation(
                        item_id=example.conversation_id,
                        example=example,
                        reference=None,
                    )
                )
                continue

            conversations.append(
                Conversation(
                    item_id=_reference_item_id(reference, example.conversation_id),
                    example=example,
                    reference=_reference_fields(reference, example.conversation_id),
                )
            )

        seen: set[str] = set()
        for conversation in conversations:
            if conversation.item_id in seen:
                raise ConfigError(f"duplicate item_id {conversation.item_id!r}")
            seen.add(conversation.item_id)

        return cls(tuple(conversations))

    def items(self) -> tuple[Item, ...]:
        return tuple(
            Item(item_id=conversation.item_id, payload=conversation)
            for conversation in self._conversations
        )

    def messages(self, item: Item) -> tuple[Message, ...]:
        conversation = self._conversation(item)
        return (
            Message("system", SYSTEM_PROMPT),
            Message("user", conversation.example.conversation_history),
        )

    def record(self, item: Item, tutor_model: str, text: str) -> dict[str, Any]:
        conversation = self._conversation(item)
        fields: dict[str, Any] = {
            "dialogue_context": conversation.example.conversation_history,
        }
        if conversation.reference is not None:
            fields = {**conversation.reference, **fields}
        return {
            "item_id": item.item_id,
            "task": FEEDBACK.task,
            "tutor_model": tutor_model,
            "tutor_response": text,
            "item": fields,
        }

    def _conversation(self, item: Item) -> Conversation:
        conversation = self._by_id.get(item.item_id)
        if conversation is None or conversation is not item.payload:
            raise ValueError(f"item {item.item_id!r} does not belong to this task")
        return conversation


def _load_references(value: object, source_sha256: str) -> dict[str, Mapping[str, Any]]:
    """Read the enriched reference file, checking it matches the dataset under the run."""

    if value is None:
        return {}
    if not isinstance(value, str) or not value:
        raise ConfigError("setting 'references' must be a non-empty string")

    path = Path(value)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read references {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: invalid JSON: {exc}") from exc

    if not isinstance(document, dict) or document.get("version") != 1:
        raise ConfigError(f"{path}: unsupported reference format version")
    if document.get("source_sha256") != source_sha256:
        raise ConfigError(f"{path}: source_sha256 does not match the dataset")

    references = document.get("references")
    if not isinstance(references, dict):
        raise ConfigError(f"{path}: no references found")
    return references


def _reference_item_id(reference: Mapping[str, Any], where: str) -> str:
    value = reference.get("item_id")
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"reference {where!r}: missing or invalid item_id")
    return value


def _reference_fields(reference: Mapping[str, Any], where: str) -> dict[str, str]:
    """The judge-only fields one reviewed reference must carry."""

    fields = {}
    for field in REFERENCE_FIELDS:
        value = reference.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"reference {where!r}: missing or invalid {field}")
        fields[field] = value
    return fields
