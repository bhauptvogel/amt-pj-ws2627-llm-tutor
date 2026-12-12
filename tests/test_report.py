"""The call record keeps the request enough to replay it, schema included."""

from __future__ import annotations

from llmtutor import report
from llmtutor.types import Message, ModelRequest

SCHEMA = {
    "type": "object",
    "properties": {"label": {"enum": ["No", "Yes"]}},
    "required": ["label"],
    "additionalProperties": False,
}


def test_request_record_carries_the_response_schema() -> None:
    request = ModelRequest(
        messages=(Message("user", "hello"),), temperature=0.0, response_schema=SCHEMA
    )

    assert report.request_record(request)["response_schema"] == SCHEMA


def test_request_record_marks_an_unconstrained_call() -> None:
    request = ModelRequest(messages=(Message("user", "hello"),), temperature=0.0)

    assert report.request_record(request)["response_schema"] is None
