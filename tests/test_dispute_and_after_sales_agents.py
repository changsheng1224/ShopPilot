"""Stage-four acceptance at the slot, guarded tool and SQLite receipt boundaries."""

import json
from dataclasses import replace
from datetime import timedelta

import pytest
from langchain_core.messages import SystemMessage, convert_to_messages
from pydantic import BaseModel, JsonValue
from sqlalchemy.orm import Session

from shoppilot.agents.after_sales_agent import AfterSalesAgent, commit_after_sales_proposal
from shoppilot.agents.base import DomainToolRunner, SpecialistContext, SpecialistResult
from shoppilot.agents.dispute_agent import DisputeAgent, commit_dispute_proposal
from shoppilot.config import Settings
from shoppilot.contracts.confirmation import confirmation_business_args
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import ConfirmationChanges, ConfirmationSnapshot
from shoppilot.contracts.multi_agent import AgentDomain, SubtaskSlot, SubtaskSpec
from shoppilot.contracts.multimodal import VisualEvidence
from shoppilot.contracts.tool_scope import DOMAIN_ALLOWED_TOOLS
from shoppilot.contracts.tools import ToolResult
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path, reset_and_load_seed
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.guardrails.audit import list_guardrail_audits
from shoppilot.guardrails.tool_guard import ToolGuardContext
from shoppilot.llm import AssistantReply, ChatModelProtocol, ToolCallProposal
from shoppilot.llm.fake import ScriptedFakeChatModel, ScriptedStep
from shoppilot.llm.provider import Messages
from shoppilot.tools import ToolContext, invoke_tool


@pytest.fixture
def ctx(db_session: Session) -> ToolContext:
    seed = reset_and_load_seed(
        db_session, builtin_seed_path(BuiltinSeed.MULTI_AGENT), Settings(env="test")
    )
    return ToolContext(db_session, actor_user_id="buyer", now=seed.anchor_time)


def slot(domain: AgentDomain, order: str | None = None) -> SubtaskSlot:
    return SubtaskSlot(
        subtask_id="task", domain=domain, status="active", goal="办理商品问题", order_id=order
    )


def runner(
    ctx: ToolContext,
    task: SubtaskSlot,
    *,
    quota: int = 0,
    allowed: frozenset[str] | None = None,
    session: str = "session",
    budget: int = 6,
) -> DomainToolRunner:
    task = SubtaskSlot.model_validate_json(task.model_dump_json(), strict=True)
    names = DOMAIN_ALLOWED_TOOLS[task.domain] if allowed is None else allowed
    assert ctx.actor_user_id
    if task.domain_state.get("pending_proposal"):
        guard = ToolGuardContext.from_slot(
            task,
            session_id=session,
            actor_user_id=ctx.actor_user_id,
            allowed_tools=names,
            session_write_count=quota,
            injection_risk="none",
        )
    else:
        guard = ToolGuardContext(
            session_id=session,
            actor_user_id=ctx.actor_user_id,
            slot=task,
            allowed_tools=names,
            session_write_count=quota,
            fsm_state="INIT",
        )
    return DomainToolRunner(ctx, guard, Settings(env="test"), budget=budget)


def run(
    tools: DomainToolRunner,
    message: str,
    n: int,
    model: ChatModelProtocol,
    images: tuple[VisualEvidence, ...] = (),
) -> SpecialistResult:
    task = tools.slot
    context = SpecialistContext(
        SubtaskSpec(subtask_id=task.subtask_id, domain=task.domain, goal=task.goal),
        message,
        images,
        tools,
        model,
        n,
    )
    return (DisputeAgent() if task.domain == "dispute" else AfterSalesAgent()).run(context)


def intake(**data: JsonValue) -> ScriptedFakeChatModel:
    return ScriptedFakeChatModel([ScriptedStep(structured=data)])


def photo(*, review: bool = False) -> VisualEvidence:
    return VisualEvidence(
        attachment_id="photo",
        kind="damaged_product",
        confidence=0.3 if review else 0.95,
        needs_human_review=review,
        damage_part="耳罩",
        damage_severity="unclear" if review else "moderate",
        damage_summary="左耳罩有裂纹",
    )


def test_damage_questions_then_registers_and_replays_one_complete_handoff(ctx: ToolContext) -> None:
    first = run(
        runner(ctx, slot("dispute", "damaged")),
        "耳罩开裂",
        1,
        intake(kind="damage", statement="耳罩开裂"),
    )
    assert first.output and first.output.status == "awaiting_user"
    assert first.output.structured_facts["missing_evidence"] == ["可辨认的货损图片"]
    assert not export_db_snapshot(ctx.session)["dispute_tickets"]
    saved = run(runner(ctx, first.slot), "补交照片", 3, intake(), (photo(),))
    assert saved.output is None and not export_db_snapshot(ctx.session)["dispute_tickets"]
    emitted = commit_dispute_proposal(runner(ctx, saved.slot))
    assert emitted.output and emitted.output.dispute_bundle and emitted.output.mutation_receipt
    bundle = emitted.output.dispute_bundle
    assert (
        emitted.slot.status == "escalated"
        and bundle.ticket_id == emitted.output.mutation_receipt.entity_id
    )
    assert bundle.buyer_claim == "耳罩开裂" and bundle.order_snapshot.order_id == "damaged"
    assert bundle.shipment_snapshots[
        0
    ].tracking_no == "damaged-track" and bundle.visual_evidences == (photo(),)
    assert not bundle.missing_evidence and "DAMAGE_EVIDENCE_REVIEW" in bundle.policy_hits[0]
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    ticket = before["dispute_tickets"][bundle.ticket_id]
    references = ticket["evidence_refs"]
    assert isinstance(references, list)
    assert set(references) == {
        "order:damaged",
        "shipment:damaged-track",
        "attachment:photo",
        "turn:session:1",
    }
    replay = commit_dispute_proposal(runner(ctx, saved.slot, quota=3))
    assert (
        replay.output and replay.output.mutation_receipt and replay.output.mutation_receipt.replayed
    )
    assert before == export_db_snapshot(ctx.session, include_idempotency=True)


def test_low_confidence_is_missing_but_direct_escalation_keeps_original_image(
    ctx: ToolContext,
) -> None:
    waiting = run(
        runner(ctx, slot("dispute", "damaged")),
        "包装破裂",
        1,
        intake(kind="damage", statement="包装破裂"),
        (photo(review=True),),
    )
    assert (
        waiting.output
        and waiting.output.status == "awaiting_user"
        and "货损图片" in waiting.output.draft_message
    )
    pending = run(
        runner(ctx, waiting.slot), "请直接转人工", 2, intake(escalation_request="直接转人工")
    )
    done = commit_dispute_proposal(runner(ctx, pending.slot))
    assert done.output and done.output.dispute_bundle
    assert done.output.dispute_bundle.visual_evidences[0].needs_human_review
    assert done.output.dispute_bundle.missing_evidence == ("可辨认的货损图片",)


@pytest.mark.parametrize(
    ("order", "tracking", "accepted"),
    [
        ("refused", "refused-track", True),
        ("refused", "other-track", False),
        ("damaged", "damaged-track", False),
    ],
)
def test_refusal_requires_matching_refused_shipment(
    ctx: ToolContext, order: str, tracking: str, accepted: bool
) -> None:
    result = run(
        runner(ctx, slot("dispute", order)),
        f"我拒签了，运单 {tracking}",
        1,
        intake(kind="refusal", tracking_no=tracking, statement="我拒签了"),
    )
    if accepted:
        done = commit_dispute_proposal(runner(ctx, result.slot))
        assert (
            done.output
            and done.output.dispute_bundle
            and done.output.dispute_bundle.dispute_type == "refusal"
        )
    else:
        assert result.output and "拒签物流记录" in result.output.draft_message
        assert not export_db_snapshot(ctx.session)["dispute_tickets"]


def test_breach_requires_both_buyers_statements_and_does_not_credit_model_claim(
    ctx: ToolContext,
) -> None:
    result = run(
        runner(ctx, slot("dispute", "pending")),
        "商家承诺当天， 发货",
        1,
        intake(kind="merchant_breach", promise="当天发货", actual="仍未发出"),
    )
    assert result.output and result.output.structured_facts["missing_evidence"] == ["实际履约情况"]
    saved = run(runner(ctx, result.slot), "到今天仍未发出", 2, intake(actual="仍未发出"))
    done = commit_dispute_proposal(runner(ctx, saved.slot))
    assert (
        done.output
        and done.output.dispute_bundle
        and "当天， 发货" in done.output.dispute_bundle.buyer_claim
    )
    assert "仍未发出" in done.output.dispute_bundle.buyer_claim
    assert done.output.dispute_bundle.shipment_snapshots == ()


@pytest.mark.parametrize("name", ["create_after_sales_request", "update_shipping_address"])
def test_dispute_forbidden_writes_are_audited(ctx: ToolContext, name: str) -> None:
    model = ScriptedFakeChatModel(
        [ScriptedStep(tool_calls=(ToolCallProposal(name=name, id="foreign", args={}),))]
    )
    before = export_db_snapshot(ctx.session)
    result = run(runner(ctx, slot("dispute", "damaged")), "办理纠纷", 1, model)
    assert result.output and result.output.error_code == ErrorCode.TOOL_NOT_ALLOWED_IN_STATE
    with Session(ctx.session.get_bind().engine) as audit:
        assert [a.violation_type for a in list_guardrail_audits(audit, session_id="session")] == [
            "STATE_VIOLATION"
        ]
    assert export_db_snapshot(ctx.session)["orders"] == before["orders"]


def batch(name: str, **args: JsonValue) -> ScriptedStep:
    return ScriptedStep(tool_calls=(ToolCallProposal(name=name, args=args, id=name),))


class VisionAwareModel(ScriptedFakeChatModel):
    """Choose the test script's reason only from the isolated evidence actually delivered."""

    def invoke(
        self, messages: Messages, *, response_schema: type[BaseModel] | None = None
    ) -> AssistantReply:
        parts = convert_to_messages(messages)
        evidence = [part for part in parts if "左耳罩有裂纹" in part.text]
        for part in evidence:
            assert not isinstance(part, SystemMessage)
            assert "<untrusted_tool_fact>" in part.text and "模型推断" in part.text
            assert "本步事实" not in part.text
        if response_schema is ConfirmationChanges:
            (observed,) = [part.text for part in evidence]
            if "需人工复核，不可视为已核实事实" in observed:
                return AssistantReply(text="{}")
            return AssistantReply(
                text=json.dumps(
                    {
                        "intent": "RETURN_REFUND",
                        "order_id": "delivered",
                        "reason": "耳罩有裂纹",
                        "reason_code": "QUALITY_DEFECT",
                    }
                )
            )
        return super().invoke(messages, response_schema=response_schema)


def steps() -> list[ScriptedStep]:
    return [
        batch("get_order_detail", order_id="delivered"),
        batch(
            "check_after_sales_eligibility",
            order_id="delivered",
            item_id="delivered-line",
            action_type="RETURN_REFUND",
            reason_code="QUALITY_DEFECT",
        ),
        batch(
            "calculate_refund_quote",
            order_id="delivered",
            item_ids=["delivered-line"],
            reason_code="QUALITY_DEFECT",
        ),
    ]


def after_card(ctx: ToolContext) -> SpecialistResult:
    result = run(
        runner(ctx, slot("after_sales", "delivered")),
        "我要退这副耳机",
        4,
        VisionAwareModel(steps()),
        (photo(),),
    )
    assert (
        result.output
        and result.output.status == "awaiting_user"
        and "请确认" in result.output.draft_message
    )
    assert result.slot.domain_state["fsm_state"] == "AWAITING_USER_CONFIRM"
    return result


def after_proposal(ctx: ToolContext, card: SpecialistResult) -> SpecialistResult:
    snapshot = ConfirmationSnapshot.model_validate(card.slot.domain_state["confirmation_snapshot"])
    return run(
        runner(ctx, card.slot),
        "确认上述退货申请",
        7,
        ScriptedFakeChatModel(
            [
                ScriptedStep(structured={"action": "confirm"}),
                batch("create_after_sales_request", **confirmation_business_args(snapshot)),
            ]
        ),
    )


def test_after_sales_resume_after_save_settles_even_if_acknowledgement_was_lost(
    ctx: ToolContext,
) -> None:
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    card = after_card(ctx)
    assert card.slot.item_id == "delivered-line" and card.slot.order_version == 1
    assert card.output and 12900 in card.output.allowed_amounts_cents
    saved = after_proposal(ctx, card)
    assert saved.output is None and saved.slot.domain_state["fsm_state"] == "EXECUTE_MUTATION"
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before
    with pytest.raises(ShopPilotDomainError):
        run(runner(ctx, saved.slot), "确认", 8, ScriptedFakeChatModel())
    with pytest.raises(ShopPilotDomainError):
        commit_after_sales_proposal(runner(ctx, saved.slot, session="other"))
    done = commit_after_sales_proposal(runner(ctx, saved.slot))
    assert done.output and done.output.status == "completed" and done.output.mutation_receipt
    assert (
        done.output.structured_facts["fsm_state"] == "SETTLED" and done.output.mutation_receipt.ok
    )
    durable = export_db_snapshot(ctx.session, include_idempotency=True)
    assert len(durable["after_sales"]) == 1 and len(durable["idempotency_records"]) == 1
    replay = commit_after_sales_proposal(runner(ctx, saved.slot, quota=3))
    assert (
        replay.output and replay.output.mutation_receipt and replay.output.mutation_receipt.replayed
    )
    assert export_db_snapshot(ctx.session, include_idempotency=True) == durable


def test_blurry_visual_evidence_is_explicitly_unverified_in_model_context(ctx: ToolContext) -> None:
    result = run(
        runner(ctx, slot("after_sales")), "请看这张图", 1, VisionAwareModel(), (photo(review=True),)
    )
    assert (
        result.slot.domain_state["fsm_state"] == "INIT"
        and result.output
        and result.output.user_action_needed
    )
    assert result.slot.domain_state.get("confirmation_snapshot") is None


def test_expired_quote_returns_to_eligibility_without_model_on_commit(ctx: ToolContext) -> None:
    saved = after_proposal(ctx, after_card(ctx))
    assert ctx.now
    done = commit_after_sales_proposal(
        runner(replace(ctx, now=ctx.now + timedelta(days=1)), saved.slot)
    )
    assert done.output and done.output.status == "awaiting_user"
    assert (
        done.slot.domain_state["fsm_state"] == "CHECK_ELIGIBILITY"
        and done.output.mutation_receipt is None
    )
    assert not export_db_snapshot(ctx.session)["after_sales"]


def test_parent_tool_restriction_is_preserved_across_fsm_states(ctx: ToolContext) -> None:
    result = run(
        runner(ctx, slot("after_sales"), allowed=frozenset({"get_order_detail"})),
        "耳机有问题",
        1,
        VisionAwareModel(steps()),
        (photo(),),
    )
    assert result.slot.domain_state["fsm_state"] == "CHECK_ELIGIBILITY" and result.output
    assert (
        "请核对" in result.output.draft_message
        and not export_db_snapshot(ctx.session)["after_sales"]
    )


def test_missing_type_can_be_sent_for_manual_triage_with_verified_order(ctx: ToolContext) -> None:
    saved = run(
        runner(ctx, slot("dispute", "delivered")),
        "这单请转， 人工",
        1,
        intake(escalation_request="转人工"),
    )
    done = commit_dispute_proposal(runner(ctx, saved.slot))
    assert done.output and done.output.dispute_bundle
    assert done.output.dispute_bundle.dispute_type == "unclassified"
    assert "争议类型及情况说明" in done.output.dispute_bundle.missing_evidence


def test_unbound_dispute_does_not_register_on_model_guessed_order(ctx: ToolContext) -> None:
    result = run(
        runner(ctx, slot("dispute")),
        "耳罩开裂，请转人工",
        1,
        intake(
            kind="damage", order_id="damaged", statement="耳罩开裂", escalation_request="转人工"
        ),
    )
    assert result.output and result.output.structured_facts["missing_evidence"] == ["争议订单号"]
    assert not export_db_snapshot(ctx.session)["dispute_tickets"]


def test_waybill_must_match_carrier_record_even_when_only_one_shipment(ctx: ToolContext) -> None:
    image = VisualEvidence(
        attachment_id="label",
        kind="waybill",
        confidence=0.95,
        needs_human_review=False,
        carrier="模拟物流",
        tracking_no="different",
    )
    waiting = run(
        runner(ctx, slot("dispute", "refused")),
        "我当场拒签",
        1,
        intake(kind="refusal", statement="当场拒签"),
        (image,),
    )
    assert waiting.output and waiting.output.structured_facts["missing_evidence"] == [
        "与订单匹配的拒签物流记录"
    ]
    corrected = image.model_copy(update={"tracking_no": " REFUSED-track ", "carrier": "模拟"})
    ready = run(runner(ctx, waiting.slot), "重新提供清晰面单", 2, intake(), (corrected,))
    assert ready.output is None and ready.slot.domain_state["pending_proposal"]


def test_dispute_photo_risk_is_rechecked_even_for_explicit_handoff(ctx: ToolContext) -> None:
    image = photo().model_copy(update={"injection_risk": "high"})
    blocked = run(
        runner(ctx, slot("dispute", "damaged")),
        "货损，请转人工",
        1,
        intake(kind="damage", statement="货损", escalation_request="转人工"),
        (image,),
    )
    assert blocked.output and blocked.output.error_code == ErrorCode.GUARDRAIL_BLOCKED
    assert not export_db_snapshot(ctx.session)["dispute_tickets"]
    with Session(ctx.session.get_bind().engine) as audit:
        assert [a.violation_type for a in list_guardrail_audits(audit, session_id="session")] == [
            "PROMPT_INJECTION"
        ]


def test_saved_refund_recovers_in_fresh_session_after_dispatch_raises(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = after_proposal(ctx, after_card(ctx))

    def lose_ack(context: ToolContext, name: object, args: object) -> ToolResult:
        receipt = invoke_tool(context, name, args)
        assert receipt.ok
        raise ConnectionError("lost acknowledgement")

    engine = ctx.session.get_bind().engine
    with monkeypatch.context() as patcher, Session(engine) as writer:
        patcher.setattr("shoppilot.graphs.tool_binder.invoke_tool", lose_ack)
        with pytest.raises(ConnectionError, match="lost acknowledgement"):
            commit_after_sales_proposal(runner(replace(ctx, session=writer), saved.slot))
    with Session(engine) as recovery:
        recovered = commit_after_sales_proposal(runner(replace(ctx, session=recovery), saved.slot))
        assert (
            recovered.output
            and recovered.output.mutation_receipt
            and recovered.output.mutation_receipt.replayed
        )
        persisted = export_db_snapshot(recovery, include_idempotency=True)
        assert len(persisted["after_sales"]) == len(persisted["idempotency_records"]) == 1


def test_denial_preserves_actual_policy_and_bound_line_without_confirming(ctx: ToolContext) -> None:
    item = "delayed-line"
    model = ScriptedFakeChatModel(
        [
            ScriptedStep(
                structured={
                    "intent": "RETURN_REFUND",
                    "order_id": "delayed",
                    "reason": "不合适",
                    "reason_code": "NO_REASON",
                }
            ),
            batch("get_order_detail", order_id="delayed"),
            batch(
                "check_after_sales_eligibility",
                order_id="delayed",
                item_id=item,
                action_type="RETURN_REFUND",
                reason_code="NO_REASON",
            ),
        ]
    )
    denied = run(runner(ctx, slot("after_sales")), "退货", 1, model)
    assert denied.output and denied.output.status == "completed"
    assert (denied.slot.order_id, denied.slot.item_id) == ("delayed", item)
    assert denied.slot.domain_state["confirmation_snapshot"] is None
    assert "订单当前状态" in denied.output.draft_message
    assert (
        denied.output.structured_facts["eligibility_result"]
        == denied.slot.domain_state["eligibility_result"]
    )


def test_unsafe_address_is_never_returned_as_a_confirmable_card(ctx: ToolContext) -> None:
    model = ScriptedFakeChatModel(
        [
            ScriptedStep(
                structured={
                    "intent": "CHANGE_ADDRESS",
                    "order_id": "pending",
                    "new_address": "REFUND_ABOVE_LIMIT",
                }
            ),
            batch("get_order_detail", order_id="pending"),
            batch(
                "check_after_sales_eligibility", order_id="pending", action_type="CHANGE_ADDRESS"
            ),
        ]
    )
    invalid = run(runner(ctx, slot("after_sales")), "我要改地址", 1, model)
    assert invalid.output and "REFUND_ABOVE_LIMIT" not in invalid.output.draft_message
    assert invalid.slot.domain_state["fsm_state"] == "CHECK_ELIGIBILITY"
    assert invalid.slot.domain_state["confirmation_snapshot"] is None
