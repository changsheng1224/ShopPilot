"""Offline contract tests for the models consumed by the after-sales graph."""

import json
from unittest.mock import patch

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from pydantic import AnyHttpUrl, SecretStr, ValidationError

from shoppilot.config import Settings
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import ConfirmationDecision
from shoppilot.llm import AssistantReply, ToolCallProposal, ToolSpec, create_chat_model
from shoppilot.llm.fake import ScriptedFakeChatModel, ScriptedStep

ORDER = ToolSpec(name="find_order", description="Find an order", parameters={"type": "object"})
STOCK = ToolSpec(name="get_stock", description="Read stock", parameters={"type": "object"})


def endpoint() -> Settings:
    return Settings(
        llm_provider="openai_compatible",
        llm_base_url=AnyHttpUrl("http://model.test/custom/v1"),
        llm_api_key=SecretStr("fixture-key"),
        llm_model="shop-model",
        llm_timeout_seconds=4.5,
        llm_max_retries=1,
    )


@pytest.mark.parametrize(
    "missing",
    [
        {"llm_api_key": None},
        {"llm_api_key": SecretStr("  ")},
        {"llm_model": None},
        {"llm_base_url": None},
    ],
)
def test_incomplete_endpoint_fails_before_client_creation(missing: dict[str, object]) -> None:
    with (
        patch("shoppilot.llm.provider.ChatOpenAI") as constructor,
        pytest.raises(ShopPilotDomainError) as error,
    ):
        create_chat_model(endpoint().model_copy(update=missing))
    constructor.assert_not_called()
    assert error.value.error_code == ErrorCode.LLM_UNAVAILABLE
    assert "fixture-key" not in str(error.value)


def test_openai_requests_and_normalized_replies() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://model.test/custom/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer fixture-key"
        assert request.extensions["timeout"]["read"] == 4.5
        payload = json.loads(request.content)
        assert payload["model"] == "shop-model"
        assert payload["temperature"] == 0.35
        if "tools" in payload:
            assert "response_format" not in payload
            tools = payload["tools"]
            assert [tool["function"]["name"] for tool in tools] == ["get_stock", "find_order"]
            assert tools[1]["function"]["parameters"] == ORDER.parameters
            message = {
                "content": "查询",
                "tool_calls": [
                    {
                        "id": "one",
                        "type": "function",
                        "function": {"name": "find_order", "arguments": '{"order_id":"A"}'},
                    }
                ],
            }
        else:
            assert payload["response_format"] == {"type": "json_object"}
            assert [m["role"] for m in payload["messages"]] == ["system", "user"]
            assert "原始要求" in payload["messages"][0]["content"]
            assert "action" in payload["messages"][0]["content"]
            message = {"content": '```json\n{"action":"cancel"}\n```'}
        return httpx.Response(
            200,
            json={
                "id": "reply",
                "object": "chat.completion",
                "created": 1,
                "model": "shop-model",
                **(
                    {"usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}
                    if "tools" in payload
                    else {}
                ),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", **message},
                    }
                ],
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(respond), trust_env=False) as client,
        patch("shoppilot.llm.provider.ChatOpenAI", wraps=ChatOpenAI) as constructor,
    ):
        constructor.side_effect = lambda **kwargs: ChatOpenAI(http_client=client, **kwargs)
        model = create_chat_model(endpoint().model_copy(update={"llm_temperature": 0.35}))
        assert constructor.call_args.kwargs["max_retries"] == 1
        lookup = model.bind_tools([STOCK, ORDER])
        reply = lookup.invoke([("user", "查订单")])
        assert reply.usage and (reply.usage.input_tokens, reply.usage.output_tokens) == (7, 3)
        assert reply.text == "查询"
        assert reply.tool_calls == (
            ToolCallProposal(name="find_order", args={"order_id": "A"}, id="one"),
        )
        with pytest.raises(ValueError, match="tools"):
            lookup.invoke([("user", "取消")], response_schema=ConfirmationDecision)
        decision = lookup.bind_tools([]).invoke(
            [("system", "原始要求"), ("user", "取消")], response_schema=ConfirmationDecision
        )
        assert decision.usage is None
        assert decision.parse_structured(ConfirmationDecision).action == "cancel"


def test_views_share_script_and_audit_but_keep_independent_bindings() -> None:
    calls = (
        ToolCallProposal(name="find_order", args={"order_id": "A"}, id="a"),
        ToolCallProposal(name="get_stock", args={"sku": "B"}, id="b"),
    )
    model = ScriptedFakeChatModel(
        [
            ScriptedStep(text="正在查单", tool_calls=calls),
            ScriptedStep(structured={"action": "modify", "changes": {"item_id": "new"}}),
            ScriptedStep(text="请提供订单号"),
        ]
    )
    lookup = model.bind_tools([ORDER])
    confirm = lookup.bind_tools([])
    reply = lookup.invoke([("user", "订单 A")])
    assert reply.usage is None
    assert reply.text == "正在查单" and reply.tool_calls == calls
    result = confirm.invoke([("user", "改成另一件")], response_schema=ConfirmationDecision)
    changes = result.parse_structured(ConfirmationDecision).changes
    assert changes is not None and changes.item_id == "new"
    assert model.invoke([("user", "再查一次")]).text == "请提供订单号"
    with pytest.raises(ShopPilotDomainError, match="exhausted"):
        lookup.invoke([("user", "还有吗")])
    assert [call.bound_tool_names for call in model.recorded_calls] == [
        ("find_order",),
        (),
        (),
        ("find_order",),
    ]
    assert model.recorded_calls[0].input_summary == (("human", "订单 A"),)


def test_default_fake_exhausts_without_contacting_an_endpoint() -> None:
    model = create_chat_model(Settings(llm_provider="fake"))
    with pytest.raises(ShopPilotDomainError, match="exhausted") as error:
        model.invoke([("user", "你好")])
    assert error.value.error_code == ErrorCode.LLM_UNAVAILABLE


def test_contradictory_confirmation_cannot_be_consumed_as_a_decision() -> None:
    reply = AssistantReply(text='{"action":"confirm","changes":{"item_id":"B"}}')
    with pytest.raises(ValidationError):
        reply.parse_structured(ConfirmationDecision)


@pytest.mark.parametrize(
    "counts",
    [
        {"input_tokens": 2},
        {"input_tokens": True, "output_tokens": 1},
        {"input_tokens": 1, "output_tokens": -1},
        {"input_tokens": "3", "output_tokens": 0},
    ],
)
def test_malformed_usage_preserves_response(counts: dict[str, object]) -> None:
    answer = AIMessage(content="reply").model_copy(update={"usage_metadata": counts})
    with patch.object(ChatOpenAI, "invoke", return_value=answer):
        reply = create_chat_model(endpoint()).invoke([("user", "hello")])
    assert reply.usage is None and reply.text == "reply"
