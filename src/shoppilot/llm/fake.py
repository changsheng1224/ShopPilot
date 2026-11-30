"""Offline model with one ordered script and audit shared by its bound views."""

import json
from collections import deque
from collections.abc import Iterable, Sequence
from copy import copy
from dataclasses import dataclass

from langchain_core.messages import convert_to_messages
from pydantic import BaseModel, JsonValue

from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.llm.provider import AssistantReply, Messages, ToolCallProposal, ToolSpec


@dataclass(frozen=True)
class ScriptedStep:
    text: str = ""
    structured: dict[str, JsonValue] | None = None
    tool_calls: tuple[ToolCallProposal, ...] = ()


@dataclass(frozen=True)
class RecordedCall:
    bound_tool_names: tuple[str, ...]
    input_summary: tuple[tuple[str, str], ...]


class ScriptedFakeChatModel:
    def __init__(self, steps: Iterable[ScriptedStep] = ()) -> None:
        self._steps = deque(steps)
        self._bound_names: tuple[str, ...] = ()
        self.recorded_calls: list[RecordedCall] = []

    def bind_tools(self, tool_specs: Sequence[ToolSpec]) -> "ScriptedFakeChatModel":
        view = copy(self)
        view._bound_names = tuple(tool.name for tool in tool_specs)
        return view

    def invoke(
        self, messages: Messages, *, response_schema: type[BaseModel] | None = None
    ) -> AssistantReply:
        summary = tuple((msg.type, str(msg.text)[:120]) for msg in convert_to_messages(messages))
        self.recorded_calls.append(RecordedCall(self._bound_names, summary))
        if not self._steps:
            raise ShopPilotDomainError(ErrorCode.LLM_UNAVAILABLE, "Model script exhausted.")
        step = self._steps.popleft()
        text = (
            json.dumps(step.structured, ensure_ascii=False)
            if step.structured is not None
            else (step.text)
        )
        return AssistantReply(text=text, tool_calls=step.tool_calls)
