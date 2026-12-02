"""Synchronous model boundary. Only the graph decides whether to execute a proposal."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from langchain_core.messages import (
    AIMessage,
    MessageLikeRepresentation,
    SystemMessage,
    convert_to_messages,
)
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from pydantic import BaseModel, JsonValue, ValidationError

from shoppilot.config import Settings
from shoppilot.contracts.common import Identifier, ReadModel
from shoppilot.contracts.dto import Count
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError


class ToolSpec(ReadModel):
    name: Identifier
    description: str
    parameters: dict[str, object]


class ToolCallProposal(ReadModel):
    name: Identifier
    args: dict[str, JsonValue]
    id: Identifier


class TokenUsage(ReadModel):
    input_tokens: Count
    output_tokens: Count


def _token_usage(answer: AIMessage) -> TokenUsage | None:
    counts = answer.usage_metadata
    if not isinstance(counts, dict):
        return None
    try:
        return TokenUsage.model_validate(
            {
                "input_tokens": counts.get("input_tokens"),
                "output_tokens": counts.get("output_tokens"),
            }
        )
    except ValidationError:
        return None


class AssistantReply(ReadModel):
    text: str
    tool_calls: tuple[ToolCallProposal, ...] = ()
    usage: TokenUsage | None = None

    def parse_structured[T: BaseModel](self, schema: type[T]) -> T:
        if self.tool_calls:
            raise ValueError("Handle tool proposals before consuming a structured decision.")
        payload = self.text.strip()
        lines = payload.splitlines()
        if (
            len(lines) >= 3
            and lines[0].strip().lower() in ("```json", "```")
            and lines[-1] == "```"
        ):
            payload = "\n".join(lines[1:-1])
        return schema.model_validate_json(payload, strict=True)


type Messages = Sequence[MessageLikeRepresentation]


class ChatModelProtocol(Protocol):
    def bind_tools(self, tool_specs: Sequence[ToolSpec]) -> "ChatModelProtocol": ...

    def invoke(
        self, messages: Messages, *, response_schema: type[BaseModel] | None = None
    ) -> AssistantReply: ...


@dataclass(frozen=True)
class DeferredChatModel:
    """Resolve the role only if a checkpointed step actually needs a model."""

    factory: Callable[[], ChatModelProtocol]

    def bind_tools(self, tool_specs: Sequence[ToolSpec]) -> ChatModelProtocol:
        return self.factory().bind_tools(tool_specs)

    def invoke(
        self, messages: Messages, *, response_schema: type[BaseModel] | None = None
    ) -> AssistantReply:
        return self.factory().invoke(messages, response_schema=response_schema)


@dataclass(frozen=True)
class _OpenAIChatModel:
    client: ChatOpenAI
    tools: tuple[ToolSpec, ...] = ()

    def bind_tools(self, tool_specs: Sequence[ToolSpec]) -> "_OpenAIChatModel":
        return _OpenAIChatModel(self.client, tuple(tool_specs))

    def invoke(
        self, messages: Messages, *, response_schema: type[BaseModel] | None = None
    ) -> AssistantReply:
        if response_schema is not None and self.tools:
            raise ValueError("Structured responses cannot be combined with tools.")
        prompt = convert_to_messages(messages)
        runnable = (
            self.client.bind_tools(
                [{"type": "function", "function": tool.model_dump()} for tool in self.tools]
            )
            if self.tools
            else self.client
        )
        if response_schema is not None:
            schema = json.dumps(response_schema.model_json_schema(), ensure_ascii=False)
            instructions: list[str] = [msg.text for msg in prompt if isinstance(msg, SystemMessage)]
            instructions.append(f"Return a JSON object matching {schema}")
            prompt = [
                SystemMessage(content="\n\n".join(instructions)),
                *(msg for msg in prompt if not isinstance(msg, SystemMessage)),
            ]
            runnable = runnable.bind(response_format={"type": "json_object"})
        try:
            answer = runnable.invoke(prompt)
        except OpenAIError:
            raise ShopPilotDomainError(ErrorCode.LLM_UNAVAILABLE, "Model request failed.") from None
        except (json.JSONDecodeError, AttributeError, IndexError, TypeError):
            # The SDK and LangChain can fail decoding a malformed 200 before returning a message.
            raise ShopPilotDomainError(
                ErrorCode.LLM_UNAVAILABLE, "Malformed model reply."
            ) from None
        if not isinstance(answer, AIMessage) or answer.invalid_tool_calls:
            raise ShopPilotDomainError(ErrorCode.LLM_UNAVAILABLE, "Invalid assistant reply.")
        try:
            proposals = tuple(
                ToolCallProposal.model_validate(
                    {"id": call["id"], "name": call["name"], "args": call["args"]}
                )
                for call in answer.tool_calls
            )
        except ValidationError:
            raise ShopPilotDomainError(
                ErrorCode.LLM_UNAVAILABLE, "Invalid tool proposal."
            ) from None
        return AssistantReply(
            text=str(answer.text), tool_calls=proposals, usage=_token_usage(answer)
        )


def create_chat_model(settings: Settings) -> ChatModelProtocol:
    if settings.llm_provider == "fake":
        from shoppilot.llm.fake import ScriptedFakeChatModel

        return ScriptedFakeChatModel()
    if (
        settings.llm_base_url is None
        or settings.llm_model is None
        or settings.llm_api_key is None
        or not settings.llm_api_key.get_secret_value().strip()
    ):
        raise ShopPilotDomainError(
            ErrorCode.LLM_UNAVAILABLE, "OpenAI-compatible mode requires a URL, model and API key."
        )
    client = ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        base_url=str(settings.llm_base_url),
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        use_responses_api=False,
    )
    return _OpenAIChatModel(client)
