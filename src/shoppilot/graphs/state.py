"""JSON checkpoint fields and per-node bookkeeping for the after-sales graph."""

import json
from collections.abc import Sequence
from typing import TypedDict

from pydantic import BaseModel

from shoppilot.contracts.fsm import FsmState, FsmTurnTrace, NodeToolTrace, ToolCallTrace
from shoppilot.contracts.tools import ToolResult
from shoppilot.graphs.guards import GuardState
from shoppilot.graphs.tool_binder import StateToolBinder
from shoppilot.llm import AssistantReply, ChatModelProtocol, ToolCallProposal
from shoppilot.tools import ToolContext


class TurnInput(TypedDict):
    user_message: str
    turn_index: int


class AfterSalesState(GuardState, total=False):
    user_message: str
    messages: list[dict[str, str]]
    reply: str
    turn_trace: dict[str, object]
    mutation_receipt: dict[str, object] | None
    escalation_info: dict[str, object] | None
    pending_proposal: dict[str, object] | None
    requested_goods: int | None
    requested_shipping: int | None


class Visit:
    """Thread-local working copy for one checkpointed node invocation."""

    def __init__(
        self,
        state: AfterSalesState,
        node: FsmState,
        model: ChatModelProtocol,
        binder: StateToolBinder,
        context: ToolContext,
        limit: int,
    ) -> None:
        self.state = state.copy()
        self.node = node
        self.binder = binder
        self.context = context
        self.state["fsm_state"] = node
        self.state["reply"] = ""
        prior = (
            FsmTurnTrace.model_validate(state["turn_trace"]) if state.get("turn_trace") else None
        )
        self.new_turn = prior is None or prior.turn_index != state["turn_index"]
        if self.new_turn:
            self.state["messages"] = [
                *state.get("messages", []),
                {"role": "user", "content": state["user_message"]},
            ]
        self.previous = prior.nodes if prior and not self.new_turn else ()
        self.start = prior.start_state if prior and not self.new_turn else node
        self.specs = binder.export_bound_tool_specs(node, state.get("intent"))
        self.model = model
        self.calls: list[ToolCallTrace] = []
        self.limit = limit
        self.event: str | None = None

    def ask(
        self, instruction: str, facts: object, schema: type[BaseModel] | None = None
    ) -> AssistantReply:
        return self.model.bind_tools(() if schema else self.specs).invoke(
            [
                ("system", instruction),
                (
                    "user",
                    json.dumps(
                        {"对话": self.state.get("messages", []), "本步事实": facts},
                        ensure_ascii=False,
                    ),
                ),
            ],
            response_schema=schema,
        )

    def dispatch(self, calls: Sequence[ToolCallProposal]) -> ToolResult:
        result = self.binder.execute_in_state(self.state, self.context, calls)
        if not calls:
            self.calls.append(ToolCallTrace(args={}, result=result))
        for call in calls:
            self.calls.append(ToolCallTrace(args=call.args, result=result))
        return result

    def read_budget(self) -> int:
        used = sum(
            len(node.calls)
            for node in self.previous
            if node.fsm_state in ("IDENTIFY_ORDER", "CHECK_ELIGIBILITY")
        )
        return self.limit - used - len(self.calls)

    def wait(self, reply: str, event: str | None = None) -> None:
        self.event = event
        self.state["reply"] = reply
        self.state["messages"] = [*self.state["messages"], {"role": "assistant", "content": reply}]

    def finish(self) -> AfterSalesState:
        node = NodeToolTrace(
            fsm_state=self.node,
            allowed_tools=tuple(t.name for t in self.specs),
            calls=tuple(self.calls),
            event=self.event,
        )
        self.state["turn_trace"] = FsmTurnTrace(
            turn_index=self.state["turn_index"],
            start_state=self.start,
            end_state=self.state["fsm_state"],
            nodes=(*self.previous, node),
            bound_order_id=self.state.get("bound_order_id"),
            bound_item_id=self.state.get("bound_item_id"),
        ).model_dump(mode="json")
        return self.state
