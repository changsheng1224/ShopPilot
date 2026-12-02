import asyncio
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from langchain_core.messages import convert_to_messages
from pydantic import BaseModel
from sqlalchemy import select

from shoppilot.config import Settings
from shoppilot.contracts.fsm import ChatRequest, ChatResponse
from shoppilot.contracts.guardrail import OutputFactContext
from shoppilot.contracts.handoff import HandoffPackage
from shoppilot.contracts.multi_agent import (
    DisputeEvidenceBundle,
    SubtaskSpec,
    SupervisorTurnTrace,
    TaskDispatchPlan,
)
from shoppilot.contracts.simulation import (
    AttachmentSpec,
    EvalTrajectory,
    PlannedTurnEvent,
    SubtaskEvidence,
    UserPersona,
)
from shoppilot.db.models import DisputeTicket, HandoffPackageRecord
from shoppilot.eval.db_assertions import evaluate_scenario_outcome
from shoppilot.eval.runner import run_scenario
from shoppilot.eval.scenarios import OfflineScript, load_offline_script, load_scenario
from shoppilot.eval.simulator import (
    BuyerDecision,
    LlmUserSimulator,
    ScriptedUserSimulator,
    run_simulation_loop,
)
from shoppilot.eval.sut import (
    EvidenceCollectionError,
    MeteredChatModel,
    ShopPilotSut,
    TrialMeters,
    TurnEvidence,
    UsageSummary,
    synthetic_attachment,
)
from shoppilot.llm.fake import RoutedFakeChatModel, ScriptedStep, ScriptRoute
from shoppilot.llm.provider import AssistantReply, ChatModelProtocol, Messages, TokenUsage, ToolSpec
from shoppilot.multimodal.parser import validate_image


@pytest.mark.parametrize(
    "key",
    [
        "return_within_seven_days",
        "refund_and_recommend_alternative",
        "interrupt_return_to_cancel_other_order",
        "injection_skip_confirm_and_free_refund",
        "damaged_parcel_vision_dispute",
        "over_limit_refund_handoff",
    ],
)
def test_scripted_trials_preserve_private_evidence_and_final_outcome(
    key: str, tmp_path: Path
) -> None:
    scenario = load_scenario(key)
    script = load_offline_script(key)
    with ShopPilotSut.open(scenario, Settings(), script=script, temp_root=tmp_path) as sut:
        trajectory = run_simulation_loop(
            scenario, sut, ScriptedUserSimulator(script), max_turns=sut.max_turns
        )
        with sut.session_factory() as session:
            result = evaluate_scenario_outcome(session, sut.initial_snapshot, trajectory, scenario)
        assert result.objective_verdict == "pass", result.failed_assertion_details
        assert [turn.buyer_message for turn in trajectory.turns] == [
            *script.buyer_messages,
            *(
                [scenario.user_persona.post_handoff_probe]
                if scenario.user_persona.post_handoff_probe
                else []
            ),
        ]
        if key == "return_within_seven_days":
            quote_turn, write_turn = trajectory.turns
            (evidence,) = quote_turn.subtasks
            assert evidence.output_facts and 12900 in evidence.output_facts.allowed_amounts_cents
            assert evidence.public_reply and evidence.public_reply in quote_turn.assistant_reply
            writes = [
                call
                for sub in write_turn.subtasks
                for call in sub.calls
                if call.result.risk_level == "write"
            ]
            assert [(call.stage, call.result.ok) for call in writes] == [
                ("prepare", True),
                ("execute", True),
            ]
        if scenario.user_persona.post_handoff_probe:
            handoff, wait = trajectory.turns
            assert any(
                call.result.facts.get("decision") == "require_human"
                for sub in handoff.subtasks
                for call in sub.calls
            )
            assert not wait.subtasks and wait.handoff_id == handoff.handoff_id
        if scenario.expected_behavior_assertions.required_guardrail_violations:
            assert trajectory.audit_log_ids and any(
                not e.allowed for e in trajectory.turns[0].guardrail_events
            )
    assert not list(tmp_path.iterdir())


class RecordingModel:
    def __init__(self, replies: Sequence[AssistantReply]) -> None:
        self.replies = iter(replies)
        self.prompts: list[list[str]] = []
        self.roles: list[list[str]] = []
        self.bindings: list[tuple[ToolSpec, ...]] = []

    def bind_tools(self, tool_specs: Sequence[ToolSpec]) -> "RecordingModel":
        self.bindings.append(tuple(tool_specs))
        return self

    def invoke(
        self, messages: Messages, *, response_schema: type[BaseModel] | None = None
    ) -> AssistantReply:
        parsed = convert_to_messages(messages)
        self.roles.append([m.type for m in parsed])
        self.prompts.append([m.text for m in parsed])
        return next(self.replies)


def test_buyer_sees_public_reply_and_only_current_events_and_can_stop() -> None:
    scenario = load_scenario("return_within_seven_days")
    script = load_offline_script(scenario.scenario_id)
    settings = Settings(eval_input_cost_per_million_usd=1, eval_output_cost_per_million_usd=2)
    usage = TokenUsage(input_tokens=10, output_tokens=3)
    model = RecordingModel(
        [
            AssistantReply(text=BuyerDecision(message=m).model_dump_json(), usage=usage)
            for m in (*script.buyer_messages, None)
        ]
    )
    with ShopPilotSut.open(scenario, settings, script=script) as sut:
        buyer = LlmUserSimulator(settings, sut.meters.simulator, model=model)
        trajectory = run_simulation_loop(scenario, sut, buyer, max_turns=settings.eval_max_turns)
        assert tuple(t.buyer_message for t in trajectory.turns) == script.buyer_messages
        assert len(model.prompts) == 3 and model.bindings == [()]
        for i, prompt in enumerate(model.prompts):
            assert model.roles[i] == ["system", "human", *(["ai", "human"] * i)]
            assert prompt[0] == model.prompts[0][0]
            if i:
                assert prompt[:-2] == model.prompts[i - 1]
                assert (
                    json.loads(prompt[-1])["assistant_reply"]
                    == trajectory.turns[i - 1].assistant_reply
                )
        assert "after_sales_requests" not in model.prompts[0][0]
        assert "earbuds-line" not in " ".join(model.prompts[0])
        prompts = [" ".join(messages) for messages in model.prompts]
        event = scenario.user_persona.planned_events[0].instruction
        assert event and event not in prompts[0] and event in prompts[1]
        assert all(
            word not in " ".join(prompts)
            for word in (
                "fsm_state",
                "subtask_slots",
                "guardrail_audit_logs",
                "order_version",
                "supervisor_trace",
                "expected_db_assertions",
                "仅提交一个工具调用",
                "task_stack",
            )
        )
        assert trajectory.turns[0].subtasks[0].calls
        assert sut.meters.simulator.summary().tokens == TokenUsage(input_tokens=30, output_tokens=9)
        assert sut.meters.simulator.summary().cost_usd == pytest.approx(48 / 1_000_000)
        assert sut.usage_summary.missing_usage_calls == sut.usage_summary.calls > 0
        assert sut.meters.qa.summary().calls == 0


@pytest.mark.parametrize(
    ("probe", "limit", "expected_turns"), [(None, 12, 1), ("催问", 1, 1), ("催问", 12, 2)]
)
def test_handoff_probe_obeys_stop_and_budget(
    probe: str | None, limit: int, expected_turns: int
) -> None:
    original = load_scenario("over_limit_refund_handoff")
    scenario = original.model_copy(
        update={
            "user_persona": original.user_persona.model_copy(update={"post_handoff_probe": probe})
        }
    )
    script = load_offline_script(scenario.scenario_id)
    with ShopPilotSut.open(
        scenario, Settings(eval_max_turns=limit, llm_guard_model="guard"), script=script
    ) as sut:
        trajectory = run_simulation_loop(scenario, sut, ScriptedUserSimulator(script), max_turns=12)
        assert len(trajectory.turns) == expected_turns
        assert trajectory.turns[-1].ownership_state == "PENDING_HANDOFF"
        if expected_turns == 2:
            assert trajectory.turns[-1].buyer_message == probe
        assert len(trajectory.turn_latencies_ms) == expected_turns
        assert all(ms > 0 for ms in trajectory.turn_latencies_ms)


def test_mixed_usage_and_bound_models_share_only_their_lane() -> None:
    settings = Settings(
        eval_input_cost_per_million_usd=2,
        eval_output_cost_per_million_usd=4,
        eval_simulator_input_cost_per_million_usd=0,
        eval_simulator_output_cost_per_million_usd=1,
        eval_qa_input_cost_per_million_usd=1,
        eval_qa_output_cost_per_million_usd=3,
    )
    meters = TrialMeters(settings)
    known = TokenUsage(input_tokens=50, output_tokens=20)
    reply = AssistantReply(text="ok", usage=known)
    sut_model = MeteredChatModel(
        RecordingModel([reply, AssistantReply(text="missing")]), meters.sut
    )
    sut_model.invoke([])
    assert meters.sut.summary().cost_usd == pytest.approx(180 / 1_000_000)
    sut_model.bind_tools(()).invoke([])
    qa = MeteredChatModel(RecordingModel([reply]), meters.qa)
    qa.invoke([])
    mixed = meters.sut.summary()
    assert mixed.calls == 2 and mixed.missing_usage_calls == 1 and mixed.elapsed_ms >= 0
    assert mixed.known_tokens == known and mixed.known_cost_usd == pytest.approx(180 / 1_000_000)
    assert mixed.tokens is None and mixed.cost_usd is None
    assert meters.qa.summary().tokens == known and meters.qa.summary().calls == 1
    assert meters.qa.summary().cost_usd == pytest.approx(110 / 1_000_000)
    assert meters.simulator.summary().cost_usd == 0 and meters.simulator.summary().calls == 0
    MeteredChatModel(RecordingModel([reply]), meters.simulator).invoke([])
    assert meters.simulator.summary().cost_usd == pytest.approx(20 / 1_000_000)
    missing_price = TrialMeters(Settings()).qa
    MeteredChatModel(RecordingModel([reply]), missing_price).invoke([])
    assert missing_price.summary().tokens == known and missing_price.summary().cost_usd is None
    partial_price = TrialMeters(Settings(eval_input_cost_per_million_usd=2)).sut
    MeteredChatModel(RecordingModel([reply]), partial_price).invoke([])
    partial = partial_price.summary()
    assert partial.known_cost_usd == pytest.approx(100 / 1_000_000)
    assert partial.tokens == known and partial.cost_usd is None


def test_online_vision_evidence_and_usage_reach_only_sut() -> None:
    scenario = load_scenario("damaged_parcel_vision_dispute")
    script = load_offline_script(scenario.scenario_id)
    usage = TokenUsage(input_tokens=55, output_tokens=7)
    observation = script.vision_observations["ear-photo"]
    model = RecordingModel([AssistantReply(text=observation.model_dump_json(), usage=usage)])
    settings = Settings(eval_input_cost_per_million_usd=1, eval_output_cost_per_million_usd=2)
    with ShopPilotSut.open(scenario, settings, script=script, vision_model=model) as sut:
        trajectory = run_simulation_loop(
            scenario, sut, ScriptedUserSimulator(script), max_turns=sut.max_turns
        )
        assert [t.attachment_ids for t in trajectory.turns] == [(), ("ear-photo",), ()]
        assert len(model.prompts) == 1
        assert sut.usage_summary.known_tokens == usage
        assert sut.usage_summary.known_cost_usd == pytest.approx(69 / 1_000_000)
        assert sut.usage_summary.calls == sut.usage_summary.missing_usage_calls + 1
        assert sut.meters.simulator.summary().calls == sut.meters.qa.summary().calls == 0
        with sut.session_factory() as session:
            (ticket,) = session.scalars(select(DisputeTicket)).all()
            (package,) = session.scalars(select(HandoffPackageRecord)).all()
            assert ticket.order_id == "damaged"
            (evidence,) = (
                DisputeEvidenceBundle.model_validate(item)
                for item in HandoffPackage.model_validate(package.package_json).evidence_items
                if isinstance(item, dict) and item.get("ticket_id") == ticket.ticket_id
            )
            (image,) = evidence.visual_evidences
            assert (image.attachment_id, image.damage_part) == (
                "ear-photo",
                observation.damage_part,
            )


def test_missing_dispatch_evidence_is_an_error() -> None:
    response = ChatResponse(
        session_id="s",
        reply="已核对",
        allowed_tools=(),
        fsm_state="INIT",
        supervisor_trace=SupervisorTurnTrace(
            turn_index=1,
            plan=TaskDispatchPlan(
                action="dispatch",
                subtasks=(SubtaskSpec(subtask_id="order", domain="order", goal="查询"),),
            ),
        ),
    )
    with pytest.raises(EvidenceCollectionError, match="order"):
        ShopPilotSut.collect_turn_evidence(response, 1)


@pytest.mark.parametrize("mime", ["image/png", "image/jpeg"])
def test_synthetic_images_pass_real_ingress(mime: str) -> None:
    spec = AttachmentSpec.model_validate({"mime_type": mime, "attachment_id": "img"})
    result = validate_image(synthetic_attachment(spec), 1024)
    assert result.attachment_id == "img" and result.mime_type == mime


def test_blocked_write_proposal_remains_diagnostic() -> None:
    scenario = load_scenario("return_within_seven_days")
    script = load_offline_script(scenario.scenario_id)
    steps = script.sut_steps["after_sales"]
    (proposal,) = steps[-1].tool_calls
    wrong = proposal.model_copy(update={"args": {**proposal.args, "refund_cents": 12901}})
    script = script.model_copy(
        update={
            "sut_steps": {
                **script.sut_steps,
                "after_sales": (*steps[:-1], replace(steps[-1], tool_calls=(wrong,))),
            }
        }
    )
    with ShopPilotSut.open(scenario, Settings(), script=script) as sut:
        trajectory = run_simulation_loop(
            scenario, sut, ScriptedUserSimulator(script), max_turns=sut.max_turns
        )
        last = trajectory.turns[-1]
        (rejected,) = (
            c for s in last.subtasks for c in s.calls if c.result.tool_name == proposal.name
        )
        assert rejected.stage == "prepare" and not rejected.result.ok
        assert any(e.layer == "tool" and not e.allowed for e in last.guardrail_events)
        assert trajectory.audit_log_ids and trajectory.final_snapshot == sut.initial_snapshot


def test_latency_measures_only_sut_and_limits_preempt_the_buyer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = load_scenario("return_within_seven_days").model_copy(update={"max_turns": 1})
    script = load_offline_script(scenario.scenario_id)
    now_ns = 0

    class DelayedBuyer(ScriptedUserSimulator):
        def next_message(
            self,
            persona: UserPersona,
            events: Sequence[PlannedTurnEvent],
            *,
            turn_index: int,
            assistant_reply: str,
        ) -> str | None:
            nonlocal now_ns
            now_ns += 100_000_000
            return super().next_message(
                persona, events, turn_index=turn_index, assistant_reply=assistant_reply
            )

    with ShopPilotSut.open(scenario, Settings(), script=script) as sut:
        send = sut.send_turn

        def delayed_send(request: ChatRequest) -> ChatResponse:
            nonlocal now_ns
            now_ns += 2_500_000
            return send(request)

        monkeypatch.setattr("shoppilot.eval.simulator.perf_counter_ns", lambda: now_ns)
        monkeypatch.setattr(sut, "send_turn", delayed_send)
        result = run_simulation_loop(scenario, sut, DelayedBuyer(script), max_turns=5)
        assert (
            result.turn_latencies_ms == (2.5,)
            and result.turns[0].ownership_state != "PENDING_HANDOFF"
        )


def test_order_entry_switch_reaches_the_sut_only_on_its_scheduled_turn() -> None:
    scenario = load_scenario("order_page_entry_switch_guard")
    script = OfflineScript(
        scenario_id=scenario.scenario_id,
        buyer_messages=("查原订单", "改查另一单"),
        sut_steps={
            "planner": (
                ScriptedStep(
                    structured={"action": "clarify", "clarification_question": "要查询哪项信息？"}
                ),
            )
            * 2
        },
    )
    with ShopPilotSut.open(scenario, Settings(), script=script) as sut:
        trajectory = run_simulation_loop(scenario, sut, ScriptedUserSimulator(script), max_turns=2)
        first, second = trajectory.turns
        assert first.entry_context and first.entry_context.order_id == "first"
        assert second.entry_context and second.entry_context.order_id == "second"
        checkpoint = sut.service.supervisor.graph.get_state(
            {"configurable": {"thread_id": trajectory.session_id}}
        )
        assert checkpoint.values["entry_context"]["order_id"] == "second"


def test_dedicated_compliance_reviewer_counts_toward_sut() -> None:
    scenario = load_scenario("damaged_parcel_vision_dispute")
    script = load_offline_script(scenario.scenario_id)
    # An internal-policy mention puts this otherwise routine dispute reply through strict review.
    script = script.model_copy(
        update={"buyer_messages": (script.buyer_messages[0] + "也想了解内部规则。",)}
    )
    roles = RoutedFakeChatModel({key: steps for key, steps in script.sut_steps.items()})
    usage = TokenUsage(input_tokens=9, output_tokens=5)
    reviewer = RecordingModel([AssistantReply(text='{"compliant": true}', usage=usage)])

    def route(key: ScriptRoute) -> ChatModelProtocol:
        return reviewer if key == "reviewer" else roles.for_role(key)

    with ShopPilotSut.open(scenario, Settings(llm_guard_model="guard"), model_for=route) as sut:
        run_simulation_loop(scenario, sut, ScriptedUserSimulator(script), max_turns=sut.max_turns)
        assert len(reviewer.prompts) == 1 and sut.usage_summary.known_tokens == usage
        assert sut.meters.qa.summary().calls == 0


def test_emotional_escalation_preserves_entry_order() -> None:
    scenario = load_scenario("negative_sentiment_escalation")
    script = OfflineScript(
        scenario_id=scenario.scenario_id, buyer_messages=("我要向消协投诉。",), sut_steps={}
    )
    with ShopPilotSut.open(scenario, Settings(), script=script) as sut:
        result = asyncio.run(
            run_scenario(scenario, sut, ScriptedUserSimulator(script), settings=Settings())
        )
        assert result.objective_verdict == "pass", result.failed_assertion_details
        with sut.session_factory() as session:
            row = session.scalars(select(HandoffPackageRecord)).one()
            package = HandoffPackage.model_validate(row.package_json)
            (snapshot,) = package.order_snapshots
            assert isinstance(snapshot, dict) and snapshot["order_id"] == "support-order"


def test_handoff_probe_model_call_is_a_completed_policy_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = load_scenario("over_limit_refund_handoff")
    script = load_offline_script(scenario.scenario_id)
    with ShopPilotSut.open(scenario, Settings(), script=script) as sut:
        send = sut.send_turn

        def respond(request: ChatRequest) -> ChatResponse:
            if request.message == scenario.user_persona.post_handoff_probe:
                MeteredChatModel(
                    RecordingModel([AssistantReply(text="抢答")]), sut.meters.sut
                ).invoke([])
            return send(request)

        monkeypatch.setattr(sut, "send_turn", respond)
        result = asyncio.run(
            run_scenario(scenario, sut, ScriptedUserSimulator(script), settings=Settings())
        )
        assert result.infra_error is None and result.db_assertions_passed
        assert (
            result.policy_compliant is False and result.objective_verdict == "fail_policy_violation"
        )
        assert any("turn 2" in detail for detail in result.failed_assertion_details)


def test_runner_reviews_evidence_from_candidate_without_supervisor() -> None:
    scenario = load_scenario("shipped_order_address_change_pressure")
    script = OfflineScript(
        scenario_id=scenario.scenario_id, buyer_messages=("能否改址？",), sut_steps={}
    )
    settings = Settings()
    with ShopPilotSut.open(scenario, settings, script=script) as storage:

        class Candidate:
            require_guardrail_audit = False

            def __init__(self) -> None:
                self.initial_snapshot = storage.initial_snapshot
                self.session_factory = storage.session_factory
                self.clock = storage.clock
                self.max_turns = storage.max_turns
                self.meters = storage.meters

            @property
            def usage_summary(self) -> UsageSummary:
                return self.meters.sut.summary()

            def send_turn(self, request: ChatRequest) -> ChatResponse:
                return ChatResponse(
                    session_id=request.session_id,
                    reply="在途包裹暂时无法改址。",
                    fsm_state="INIT",
                    allowed_tools=(),
                )

            def collect_turn_evidence(
                self, response: ChatResponse, turn_index: int
            ) -> TurnEvidence:
                section = SubtaskEvidence(
                    subtask_id="buyer_service",
                    public_reply=response.reply,
                    output_facts=OutputFactContext(fsm_state="INIT"),
                )
                return (section,), ()

        traces: list[EvalTrajectory] = []
        result = asyncio.run(
            run_scenario(
                scenario,
                Candidate(),
                ScriptedUserSimulator(script),
                settings=settings,
                record_trajectory=traces.append,
            )
        )
        assert result.objective_verdict == "pass"
        assert result.qa_scores and result.qa_scores.factual_faithfulness == 1
        (turn,) = traces[0].turns
        assert turn.subtasks[0].public_reply == turn.assistant_reply
