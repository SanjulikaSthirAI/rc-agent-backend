"""Request/response models."""

from dataclasses import dataclass
from typing import Any


@dataclass
class ToolCall:
    """A single tool invocation in the agent loop."""
    name: str
    arguments: dict[str, Any]
    result: str
    duration_ms: float


@dataclass
class QueryResponse:
    """The final response from the agent."""
    answer: str
    tool_calls: list[ToolCall]
    run_id: str
    total_duration_ms: float
