"""Model interfaces used by the after-sales graph."""

from shoppilot.llm.provider import (
    AssistantReply,
    ChatModelProtocol,
    ToolCallProposal,
    ToolSpec,
    create_chat_model,
)

__all__ = [
    "AssistantReply",
    "ChatModelProtocol",
    "ToolCallProposal",
    "ToolSpec",
    "create_chat_model",
]
