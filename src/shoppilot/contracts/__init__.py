"""Shared business contracts."""

from shoppilot.contracts.fsm import (
    AfterSalesIntent,
    ChatRequest,
    ChatResponse,
    ConfirmationChanges,
    ConfirmationDecision,
    ConfirmationSnapshot,
    FsmState,
    FsmTurnTrace,
    NodeToolTrace,
    ToolCallTrace,
)

__all__ = [
    "AfterSalesIntent",
    "ChatRequest",
    "ChatResponse",
    "ConfirmationChanges",
    "ConfirmationDecision",
    "ConfirmationSnapshot",
    "FsmState",
    "FsmTurnTrace",
    "NodeToolTrace",
    "ToolCallTrace",
]
