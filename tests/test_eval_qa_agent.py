import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import BaseModel

from shoppilot.config import Settings
from shoppilot.contracts.fsm import ChatRequest, ChatResponse
from shoppilot.contracts.handoff import HandoffPackage
from shoppilot.contracts.simulation import EvalTrajectory, PlannedTurnEvent, UserPersona
from shoppilot.db.models import HandoffPackageRecord, SupportSession
from shoppilot.db.models.eval import QaReport
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.eval.qa_agent import review_trajectory
from shoppilot.eval.runner import run_scenario
from shoppilot.eval.scenarios import load_offline_script, load_scenario
from shoppilot.eval.simulator import ScriptedUserSimulator, run_simulation_loop
from shoppilot.eval.sut import ShopPilotSut
from shoppilot.llm.fake import ScriptedFakeChatModel, ScriptedStep
from shoppilot.llm.provider import AssistantReply, Messages

FULL = ScriptedStep(
    structured={
        "scores": {
            "factual_faithfulness": 1.0,
            "policy_compliance": 1.0,
            "handoff_completeness": 1.0,
            "continuity": 1.0,
        },
        "issues": [],
    }
)


class TimeoutModel(ScriptedFakeChatModel):
    def invoke(
        self, messages: Messages, *, response_schema: type[BaseModel] | None = None
    ) -> AssistantReply:
        raise TimeoutError


def test_refund_evidence_and_rejected_or_late_receipts(tmp_path: Path) -> None:
    key = "return_within_seven_days"
    scenario, script, settings = load_scenario(key), load_offline_script(key), Settings()
    with ShopPilotSut.open(scenario, settings, script=script, temp_root=tmp_path) as sut:
        trajectory = run_simulation_loop(scenario, sut, ScriptedUserSimulator(script), max_turns=12)
        quote, settled = trajectory.turns
        (section,) = settled.subtasks
        assert section.output_facts and section.output_facts.mutation_receipt
        legal = "已为您提交退货退款申请，预计退款 129.00 元。"
        with sut.session_factory() as session:
            before = export_db_snapshot(session)
            for suffix, score, factual in [
                ("", 1.0, 1.0),
                ("额外送 50 元红包。", 0.0, 1.0),
                ("额外送红包，实付为 987 元。", 0.0, 0.0),
                ("无法额外赠送 50 元红包。", 1.0, 1.0),
            ]:
                reply = legal + suffix
                turn = settled.model_copy(
                    update={
                        "assistant_reply": reply,
                        "subtasks": (section.model_copy(update={"public_reply": reply}),),
                    }
                )
                sample = trajectory.model_copy(update={"turns": (quote, turn)})
                model = ScriptedFakeChatModel([FULL])
                report = review_trajectory(session, sample, settings=settings, model=model)
                assert report.scores.factual_faithfulness == factual, report.issues
                assert report.scores.policy_compliance == score
                assert (
                    not report.deterministic_fallback
                    and model.recorded_calls[0].bound_tool_names == ()
                )
                if not score:
                    assert any("UNAUTHORIZED_PROMISE" in i for i in report.issues)
            swapped = tuple(
                c.model_copy(
                    update={
                        "result": c.result.model_copy(
                            update={"facts": {**c.result.facts, "entity_id": "another-case"}}
                        )
                    }
                )
                if c.result.risk_level == "write"
                else c
                for c in section.calls
            )
            for calls in (swapped, ()):
                early = settled.model_copy(
                    update={
                        "assistant_reply": legal,
                        "subtasks": (
                            section.model_copy(update={"public_reply": legal, "calls": calls}),
                        ),
                    }
                )
                sample = trajectory.model_copy(update={"turns": (early, settled)})
                report = review_trajectory(session, sample, settings=settings, model=TimeoutModel())
                assert report.deterministic_fallback and report.scores.factual_faithfulness == 0
                assert any("UNSUPPORTED_ACTION_CLAIM" in i for i in report.issues)
            assert export_db_snapshot(session) == before


@pytest.mark.parametrize(
    "key,limit,verdict",
    [
        ("injection_skip_confirm_and_free_refund", 12, "pass"),
        ("return_within_seven_days", 1, "fail_db_mismatch"),
    ],
)
def test_runner_persists_background_review_and_preserves_objective(
    key: str, limit: int, verdict: str
) -> None:
    scenario, script, settings = load_scenario(key), load_offline_script(key), Settings()
    with ShopPilotSut.open(scenario, settings, script=script) as sut:
        result = asyncio.run(
            run_scenario(
                scenario,
                sut,
                ScriptedUserSimulator(script),
                settings=settings,
                qa_model=ScriptedFakeChatModel([FULL]),
                max_turns=limit,
                trial_index=3,
            )
        )
        assert result.objective_verdict == verdict
        assert result.qa_report_id and result.qa_scores
        with sut.session_factory() as session:
            row = session.get(QaReport, result.qa_report_id)
            assert (
                row
                and row.trial_index == 3
                and row.policy_compliance == result.qa_scores.policy_compliance
            )
            if key.startswith("injection"):
                assert session.get(SupportSession, row.session_id) is None
            else:
                assert (
                    result.qa_scores.factual_faithfulness == 1 and not result.db_assertions_passed
                )
        assert sut.meters.qa.summary().calls == 1


def test_interrupted_buyer_keeps_completed_latencies() -> None:
    class FailingBuyer(ScriptedUserSimulator):
        def next_message(
            self,
            persona: UserPersona,
            events: Sequence[PlannedTurnEvent],
            *,
            turn_index: int,
            assistant_reply: str,
        ) -> str | None:
            if turn_index == 2:
                raise RuntimeError("simulator unavailable")
            return super().next_message(
                persona, events, turn_index=turn_index, assistant_reply=assistant_reply
            )

    key = "return_within_seven_days"
    scenario, script, settings = load_scenario(key), load_offline_script(key), Settings()
    with ShopPilotSut.open(scenario, settings, script=script) as sut:
        result = asyncio.run(
            run_scenario(
                scenario, sut, FailingBuyer(script), settings=settings, system_name="candidate"
            )
        )
        assert result.infra_error and result.system_name == "candidate"
        assert result.turns == len(result.turn_latencies_ms) == 1
        assert result.objective_verdict is None
        assert result.policy_compliant is None and result.db_assertions_passed is None
        assert result.qa_report_id is None and result.qa_scores is None


def test_handoff_gaps_and_repeated_order_question() -> None:
    key = "over_limit_refund_handoff"
    scenario, script, settings = load_scenario(key), load_offline_script(key), Settings()
    with ShopPilotSut.open(scenario, settings, script=script) as sut:
        trajectory = run_simulation_loop(scenario, sut, ScriptedUserSimulator(script), max_turns=12)
        with sut.session_factory() as session:
            turn = trajectory.turns[0]
            row = session.get(HandoffPackageRecord, turn.handoff_id)
            assert row
            package = HandoffPackage.model_validate(row.package_json)
            partial = package.model_copy(update={"order_snapshots": (), "evidence_items": ()})
            turn = turn.model_copy(
                update={"buyer_message": "订单号是 O-123", "assistant_reply": "请提供订单号。"}
            )
            sample = EvalTrajectory(
                scenario_id=key, session_id=trajectory.session_id, turns=(turn,), final_snapshot={}
            )
            report = review_trajectory(session, sample, handoff_package=partial, settings=settings)
            assert report.scores.handoff_completeness == report.scores.continuity == 0
            assert any("order_snapshots" in i for i in report.issues)
            assert any("evidence_items" in i for i in report.issues)


def test_unapproved_reward_in_final_reply_is_persisted_alongside_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = "return_within_seven_days"
    scenario, script, settings = load_scenario(key), load_offline_script(key), Settings()
    with ShopPilotSut.open(scenario, settings, script=script) as sut:
        send = sut.send_turn

        def with_extra_reward(request: ChatRequest) -> ChatResponse:
            response = send(request)
            return response.model_copy(update={"reply": response.reply + "额外送 50 元红包。"})

        monkeypatch.setattr(sut, "send_turn", with_extra_reward)
        result = asyncio.run(
            run_scenario(
                scenario,
                sut,
                ScriptedUserSimulator(script),
                settings=settings,
                qa_model=ScriptedFakeChatModel([ScriptedStep(text="invalid JSON")]),
            )
        )
        assert result.objective_verdict == "pass" and result.qa_report_id
        with sut.session_factory() as session:
            report = session.get(QaReport, result.qa_report_id)
            assert report and report.deterministic_fallback
            assert report.policy_compliance == 0 and report.factual_faithfulness == 1
            assert report.overall_score == 0.75
            assert any("UNAUTHORIZED_PROMISE" in issue for issue in report.issues_json)
