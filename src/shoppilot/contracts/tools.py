"""Agent-facing tool risk levels and structured execution envelopes."""

from typing import Literal

from pydantic import Field

from shoppilot.contracts.common import Identifier, ReadModel
from shoppilot.contracts.errors import ErrorCode

type ToolRiskLevel = Literal["read", "write"]


class ToolResult(ReadModel):
    ok: bool
    tool_name: Identifier
    risk_level: ToolRiskLevel
    facts: dict[str, object] = Field(default_factory=dict)
    policy_notice: str | None = None
    error_code: ErrorCode | None = None
    detail: str | None = None


class RecordedToolCall(ReadModel):
    stage: Literal["prepare", "execute"]
    result: ToolResult
