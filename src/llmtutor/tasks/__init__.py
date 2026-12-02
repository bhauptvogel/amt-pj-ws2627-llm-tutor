"""The task layer: the educational situations a run poses.

A task turns a dataset into items, gives each item a conversation and records the answer
for the judge. Loading the package registers the built-in tasks by name.
"""

from llmtutor.tasks.bea2025 import BEA2025Example, load_bea2025, load_bea2025_bytes
from llmtutor.tasks.bea2025_task import BEA2025Task
from llmtutor.tasks.registry import (
    TASKS,
    Task,
    create_task,
    register_task,
    task_names,
)

__all__ = [
    "TASKS",
    "BEA2025Example",
    "BEA2025Task",
    "Task",
    "create_task",
    "load_bea2025",
    "load_bea2025_bytes",
    "register_task",
    "task_names",
]
