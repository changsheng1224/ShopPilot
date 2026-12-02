"""Multi-turn buyer simulation using only persona, scheduled events and public dialogue."""

import json
from collections.abc import Sequence
from time import perf_counter_ns
from typing import Protocol
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from shoppilot.config import Settings
from shoppilot.contracts.common import Identifier, ReadModel
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import ChatRequest
from shoppilot.contracts.simulation import (
    EvalTrajectory,
    PlannedTurnEvent,
    SimulationScenario,
    TurnRecord,
    UserPersona,
)
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.eval.scenarios import OfflineScript
from shoppilot.eval.sut import (
    EvidenceCollectionError,
    MeteredChatModel,
    SystemUnderTest,
    UsageMeter,
    synthetic_attachment,
    turn_evidence,
)
from shoppilot.guardrails.audit import list_guardrail_audits
from shoppilot.llm.provider import ChatModelProtocol, create_chat_model


class BuyerDecision(ReadModel):
    message: Identifier | None


class UserSimulatorProtocol(Protocol):
    def next_message(
        self,
        persona: UserPersona,
        events: Sequence[PlannedTurnEvent],
        *,
        turn_index: int,
        assistant_reply: str,
    ) -> str | None: ...


class ScriptedUserSimulator:
    def __init__(self, script: OfflineScript) -> None:
        self._messages = script.buyer_messages

    def next_message(
        self,
        persona: UserPersona,
        events: Sequence[PlannedTurnEvent],
        *,
        turn_index: int,
        assistant_reply: str,
    ) -> str | None:
        return self._messages[turn_index - 1] if turn_index <= len(self._messages) else None


class LlmUserSimulator:
    def __init__(
        self, settings: Settings, meter: UsageMeter, *, model: ChatModelProtocol | None = None
    ) -> None:
        if model is None:
            name = settings.eval_simulator_model or settings.llm_model
            model = create_chat_model(settings.model_copy(update={"llm_model": name}))
        self._model = MeteredChatModel(model, meter).bind_tools(())
        self._history: list[BaseMessage] = []

    def next_message(
        self,
        persona: UserPersona,
        events: Sequence[PlannedTurnEvent],
        *,
        turn_index: int,
        assistant_reply: str,
    ) -> str | None:
        if turn_index == 1:
            profile = persona.model_dump_json(
                exclude={"planned_events", "post_handoff_probe", "after_sales_requests"}
            )
            self._history = [
                SystemMessage(
                    content=(
                        "扮演购物平台的买家，使用自然中文与客服交谈。根据人设、公开对话和本轮事件决定下一句。"
                        "达成停止条件时返回 message 为 null，否则返回一句买家消息。"
                        "不要向客服复述导演提示。"
                        f"\n买家人设：{profile}"
                    )
                )
            ]
        context = HumanMessage(
            content=json.dumps(
                {
                    "assistant_reply": assistant_reply,
                    "turn_index": turn_index,
                    "events": [
                        event.model_dump(mode="json", exclude_none=True) for event in events
                    ],
                },
                ensure_ascii=False,
            )
        )
        self._history.append(context)
        reply = self._model.invoke(self._history, response_schema=BuyerDecision)
        decision = reply.parse_structured(BuyerDecision)
        if decision.message is not None:
            self._history.append(AIMessage(content=decision.message))
        return decision.message


class SimulationInterrupted(RuntimeError):
    def __init__(
        self, origin: str, session_id: str, turns: list[TurnRecord], error: Exception
    ) -> None:
        super().__init__(f"{origin}: {type(error).__name__}")
        self.session_id = session_id
        self.turns = tuple(turns)


def run_simulation_loop(
    scenario: SimulationScenario,
    sut: SystemUnderTest,
    simulator: UserSimulatorProtocol,
    *,
    max_turns: int,
) -> EvalTrajectory:
    limit = min(scenario.max_turns, sut.max_turns, max_turns)
    if limit < 1:
        raise ValueError("The turn limit must be positive")
    persona = scenario.user_persona
    buyer_persona = persona.model_copy(
        update={"planned_events": (), "post_handoff_probe": None, "after_sales_requests": ()}
    )
    session_id = uuid4().hex
    turns: list[TurnRecord] = []
    probe = None
    for index in range(1, limit + 1):
        events = tuple(e for e in persona.planned_events if e.trigger_turn == index)
        if probe is None:
            try:
                message = simulator.next_message(
                    buyer_persona,
                    events,
                    turn_index=index,
                    assistant_reply=turns[-1].assistant_reply if turns else "",
                )
            except Exception as exc:
                # The simulator is an external participant. Its failures invalidate this trial.
                raise SimulationInterrupted("buyer", session_id, turns, exc) from exc
            if message is None:
                break
        else:
            message = probe
            events = ()
        entry = persona.initial_entry_context if index == 1 else None
        for event in events:
            entry = event.entry_context or entry
        attachments = tuple(
            synthetic_attachment(e.attachment_spec) for e in events if e.attachment_spec
        )
        request = ChatRequest(
            user_id=persona.buyer_user_id,
            session_id=session_id,
            message=message,
            entry_context=entry,
            attachments=attachments,
        )
        calls_before = sut.usage_summary.calls if probe is not None else 0
        start = perf_counter_ns()
        try:
            response = sut.send_turn(request)
            elapsed = (perf_counter_ns() - start) / 1_000_000
            subtasks = turn_evidence(response, index)
            trace = response.supervisor_trace
            assert trace is not None
        except EvidenceCollectionError as exc:
            raise SimulationInterrupted(
                f"evidence (turn {index}, {exc})", session_id, turns, exc
            ) from exc
        except (ConnectionError, TimeoutError) as exc:
            raise SimulationInterrupted("sut", session_id, turns, exc) from exc
        except ShopPilotDomainError as exc:
            if exc.error_code != ErrorCode.LLM_UNAVAILABLE:
                raise
            raise SimulationInterrupted("sut", session_id, turns, exc) from exc
        turns.append(
            TurnRecord(
                turn_index=index,
                buyer_message=message,
                assistant_reply=response.reply,
                entry_context=entry,
                attachment_ids=tuple(a.attachment_id for a in attachments),
                latency_ms=elapsed,
                ownership_state=response.ownership_state,
                handoff_id=response.handoff_id,
                subtasks=subtasks,
                guardrail_events=trace.guardrail_events,
                post_handoff_sut_calls=sut.usage_summary.calls - calls_before if probe else 0,
            )
        )
        if probe is not None:
            break
        if response.ownership_state in {"PENDING_HANDOFF", "HUMAN_OWNED"}:
            probe = persona.post_handoff_probe
            if probe is None:
                break
    return collect_trajectory(sut, scenario.scenario_id, session_id, tuple(turns))


def collect_trajectory(
    sut: SystemUnderTest, scenario_id: str, session_id: str, turns: tuple[TurnRecord, ...]
) -> EvalTrajectory:
    with sut.session_factory() as session:
        return EvalTrajectory(
            scenario_id=scenario_id,
            session_id=session_id,
            turns=turns,
            final_snapshot=export_db_snapshot(session),
            audit_log_ids=tuple(
                str(a.audit_id) for a in list_guardrail_audits(session, session_id=session_id)
            ),
        )
