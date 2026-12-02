"""Task selection by name: registration, lookup and construction from a dataset."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Protocol, Self

from llmtutor.registry import Registry
from llmtutor.types import Item, Message

if TYPE_CHECKING:
    from llmtutor.config import Dataset

TASKS: Registry[Task] = Registry("task")


class Task(Protocol):
    """The seam a dataset run poses: items in, one conversation and one record out.

    The task owns the item schema, the tutor prompt and the judge-visible item fields. The
    runner owns sampling, retries and artefacts, so a task never builds a `ModelRequest`
    itself and cannot drift from the shared sampling block.
    """

    prompt_id: str
    prompt_version: int

    def items(self) -> tuple[Item, ...]: ...

    def messages(self, item: Item) -> tuple[Message, ...]: ...

    def record(self, item: Item, tutor_model: str, text: str) -> dict[str, Any]: ...


class FromDataset(Protocol):
    """The builder contract every task implements."""

    @classmethod
    def from_dataset(
        cls,
        entry: Mapping[str, Any],
        dataset: Dataset,
    ) -> Self: ...


def register_task(name: str) -> Callable[[type[FromDataset]], type[FromDataset]]:
    """Register a task class under a config name."""

    def decorator(cls: type[FromDataset]) -> type[FromDataset]:
        TASKS.register(name, cls)  # type: ignore[arg-type]
        return cls

    return decorator


def task_names() -> tuple[str, ...]:
    return TASKS.names()


def create_task(
    name: str,
    entry: Mapping[str, Any],
    dataset: Dataset,
) -> Task:
    """Build one task from its settings and the dataset bytes the run hashed."""

    cls = TASKS.get(name)
    return cls.from_dataset(entry, dataset)
