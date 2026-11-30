"""Offline integration checks for the third-party interfaces used by the FSM."""

import json
from pathlib import Path
from typing import TypedDict

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import SecretStr

from shoppilot.contracts.fsm import ConfirmationDecision


class CounterState(TypedDict):
    count: int


def test_compiled_graph_restores_sqlite_checkpoint(tmp_path: Path) -> None:
    def increment(state: CounterState) -> CounterState:
        return {"count": state["count"] + 1}

    graph = StateGraph(CounterState)
    graph.add_node("increment", increment)
    graph.add_edge(START, "increment")
    graph.add_edge("increment", END)
    config: RunnableConfig = {"configurable": {"thread_id": "isolated-session"}}
    db = tmp_path / "checkpoints.db"
    with SqliteSaver.from_conn_string(str(db)) as saver:
        graph.compile(checkpointer=saver).invoke({"count": 2}, config)
    with SqliteSaver.from_conn_string(str(db)) as reopened:
        restored = graph.compile(checkpointer=reopened).get_state(config)
        assert restored.values["count"] == 3 and restored.next == ()
    db.unlink()


def test_chat_model_binds_tools_and_parses_confirmations() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        (tool,) = json.loads(request.content)["tools"]
        function = tool["function"]
        assert tool["type"] == "function" and function["name"] == "ConfirmationDecision"
        assert "action" in function["parameters"]["properties"]
        call = {
            "id": "call-1",
            "type": "function",
            "function": {"name": "ConfirmationDecision", "arguments": '{"action":"clarify"}'},
        }
        return httpx.Response(
            200,
            json={
                "id": "completion-1",
                "object": "chat.completion",
                "created": 1,
                "model": "fixture",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                    }
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond), trust_env=False) as client:
        model = ChatOpenAI(
            model="fixture",
            api_key=SecretStr("offline-fixture"),
            base_url="http://model.test/v1",
            http_client=client,
            max_retries=0,
            use_responses_api=False,
        )
        message = model.bind_tools([ConfirmationDecision]).invoke("请澄清")
        assert isinstance(message, AIMessage)
        assert [(call["name"], call["args"]) for call in message.tool_calls] == [
            ("ConfirmationDecision", {"action": "clarify"})
        ]
        decision = model.with_structured_output(
            ConfirmationDecision, method="function_calling"
        ).invoke("请澄清")
        assert isinstance(decision, ConfirmationDecision) and decision.action == "clarify"
