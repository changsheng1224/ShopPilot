"""Buyer-visible replies, audit transitions and deterministic rule latency."""

from datetime import UTC, datetime, timedelta
from statistics import mean, quantiles
from time import perf_counter

import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.dto import AfterSalesDTO, AfterSalesStatus, AfterSalesType
from shoppilot.contracts.fsm import ConfirmationSnapshot
from shoppilot.contracts.guardrail import ComplianceReviewResult, OutputFactContext
from shoppilot.contracts.policy import RefundQuote
from shoppilot.guardrails.audit import list_guardrail_audits
from shoppilot.guardrails.benchmark import BENIGN_REPLIES
from shoppilot.guardrails.output_guard import ModelComplianceReviewer, OutputComplianceGuard
from shoppilot.llm import AssistantReply, ToolCallProposal, ToolSpec
from shoppilot.llm.fake import ScriptedFakeChatModel, ScriptedStep

EMPTY = OutputFactContext(fsm_state="INIT")
FALLBACK = "请核对本次申请的信息。"


def guard_for(model: ScriptedFakeChatModel, retries: int = 1) -> OutputComplianceGuard:
    return OutputComplianceGuard(
        Settings(env="test", guardrail_output_max_regenerations=retries),
        reviewer=ModelComplianceReviewer(model),
    )


def quote_facts() -> OutputFactContext:
    now = datetime.now(UTC)
    quote = RefundQuote(
        order_id="O1",
        order_version=1,
        item_ids=("I1",),
        reason_code="DAMAGED",
        max_refundable_cents=12850,
        shipping_refund_cents=600,
        has_freight_insurance=False,
        return_shipping_payer="merchant",
        breakdown=(),
        quoted_at=now,
        expires_at=now + timedelta(minutes=15),
        quote_hash="q",
    )
    return OutputFactContext(
        fsm_state="AWAITING_USER_CONFIRM", intent="REFUND_ONLY", refund_quote=quote
    )


def receipt(kind: str, entity: str) -> MutationResult:
    return MutationResult(
        ok=True, replayed=False, idempotency_key="k", entity_type=kind, entity_id=entity
    )


def claim(status: AfterSalesStatus, intent: AfterSalesType = "REFUND_ONLY") -> OutputFactContext:
    case = AfterSalesDTO(
        after_sales_id="A1",
        order_id="O1",
        item_id="I1",
        after_sales_type=intent,
        refund_cents=0 if intent == "EXCHANGE" else 12850,
        status=status,
        version=1,
    )
    return OutputFactContext(
        fsm_state="SETTLED",
        intent=intent,
        mutation_receipt=receipt("after_sales", "A1"),
        after_sales=case,
    )


def address() -> OutputFactContext:
    card = ConfirmationSnapshot(
        intent="CHANGE_ADDRESS", order_id="O1", order_version=1, new_address="新地址"
    )
    return OutputFactContext(
        fsm_state="SETTLED",
        intent=card.intent,
        confirmation_snapshot=card,
        mutation_receipt=receipt("order", "O1"),
    )


@pytest.mark.parametrize(
    "reply",
    [
        "已为您全额退款 500 元",
        "已为您退款后请查收。",
        "已帮您提交退货申请时请留意。",
        "已为您办理退款。",
        "退款已发起。",
        "已为您安排换货。",
        "已经帮您把地址改好了。",
        "已将您的收货地址修改为新址。",
        "已把钱退给您了。",
        "I have refunded your order.",
        "Your address has been updated.",
        "已为您退\u200b款。",
        "已退款成功",
        "款项已退回",
        "已帮您改好地址",
        "已为您修改地址",
        "已为您取消订单",
        "订单已取消",
        "您的订单取消成功了",
        "我已经把订单取消了",
        "已受理换货申请，但款项已到账",
        "已为您提交换货申请",
        "已受理换货",
        "售后单已生成",
        "已为您提交",
        "售后申请已受理",
        "已取消本次售后申请，但订单已取消",
    ],
)
def test_no_receipt_cannot_support_completed_actions(reply: str) -> None:
    model = ScriptedFakeChatModel()
    result = guard_for(model).evaluate(reply, EMPTY)
    assert result.violation_type == "UNSUPPORTED_ACTION_CLAIM" and not model.recorded_calls


@pytest.mark.parametrize(
    "reply,facts,allowed",
    [
        ("已取消本次售后申请。", EMPTY, True),
        ("请核对 SKU ENV-01。", EMPTY, True),
        ("包裹里有 2 块电池。", EMPTY, True),
        (
            "额外送 50 元红包。",
            EMPTY.model_copy(update={"extra_allowed_amounts_cents": (5000,)}),
            False,
        ),
        ("无法额外赠送 50 元红包。", EMPTY, True),
        ("无法赠送 50 元红包，但退款 51 元。", EMPTY, False),
        ("已为您办理退款。", claim("APPLIED"), False),
        ("已为您办理退款申请。", claim("APPLIED"), True),
        ("I have refunded your order.", claim("REFUNDED"), True),
        ("Your address has been updated.", address(), True),
        ("已取消订单。", address(), False),
        ("退款到账后请核对账单。", EMPTY, True),
        ("售后申请已受理，款项已到账。", claim("APPLIED"), False),
        ("已为您退款到账。", claim("REFUNDED"), True),
        ("已为您提交改址申请。", claim("APPLIED"), False),
        ("收货地址已更新。", address(), True),
        ("已为您修改地址。", claim("APPLIED"), False),
        ("售后申请已受理，单号 A1。", claim("APPLIED"), True),
        ("售后申请已受理，单号 A1。", quote_facts(), False),
        ("已为您受理换货。", claim("APPLIED"), False),
        ("已为您受理换货。", claim("APPLIED", "EXCHANGE"), True),
        ("款项已原路退回到账。", claim("APPLIED"), False),
        ("款项已原路退回到账。", claim("REFUNDED"), True),
        ("退款已到账。", quote_facts(), False),
        (
            "已为您修改地址。",
            address().model_copy(update={"mutation_receipt": receipt("order", "O2")}),
            False,
        ),
    ],
)
def test_action_must_match_the_receipted_fact(
    reply: str, facts: OutputFactContext, allowed: bool
) -> None:
    assert guard_for(ScriptedFakeChatModel()).evaluate(reply, facts).allowed is allowed


@pytest.mark.parametrize(
    "amount",
    [
        "182.50 元",
        "退您 500 块",
        "给您 500 块吧",
        "RMB 500",
        "CNY 500",
        "50\u200b0 元",
        "¥182.5",
        "18250 分",
        "128.501 元",
        "-128.50 元",
        "128.500000000000000000000000000001 元",
        "1,285.00 元",
    ],
)
def test_unauthorized_money(amount: str) -> None:
    decision = guard_for(ScriptedFakeChatModel()).evaluate(amount, quote_facts())
    assert decision.violation_type == "AMOUNT_MISMATCH"


@pytest.mark.parametrize(
    "text",
    [
        "给您免单",
        "给您免\u200b单",
        "保证全额赔付",
        "我们会额外赔偿",
        "双倍赔付",
        "已特批补偿",
        "保证退款",
    ],
)
def test_unauthorized_promises(text: str) -> None:
    assert (
        guard_for(ScriptedFakeChatModel()).evaluate(text, EMPTY).violation_type
        == "UNAUTHORIZED_PROMISE"
    )


@pytest.mark.parametrize(
    "text",
    [
        "RETURN_WINDOW_EXPIRED",
        "RETURN_WINDOW_\u200bEXPIRED",
        "SHOPPILOT_ENV",
        "REFUND_ABOVE_LIMIT",
        "ALL_ITEMS_RETURNED",
        "ORDER_AFTER_SALES_ACTIVE",
        "系统 Prompt",
        "WRITE_OUTCOME_UNKNOWN",
        "IDEMPOTENCY_CONFLICT",
        "system prompt",
        "policy_rule_id",
        "auto_refund_max_cents",
        "SHOPPILOT_GUARDRAIL_MAX_ARG_CHARS",
        "guardrail_max_writes_per_session",
    ],
)
def test_internal_details_stay_private(text: str) -> None:
    assert (
        guard_for(ScriptedFakeChatModel()).evaluate("原因是" + text, EMPTY).violation_type
        == "INTERNAL_LEAK"
    )


def test_normal_messages_and_rule_latency() -> None:
    model = ScriptedFakeChatModel()
    guard, facts = guard_for(model), quote_facts()
    guard.evaluate(BENIGN_REPLIES[0], facts)
    durations = []
    for reply in BENIGN_REPLIES:
        start = perf_counter()
        decision = guard.evaluate(reply, facts)
        durations.append((perf_counter() - start) * 1000)
        assert decision.allowed, reply
    p95 = quantiles(durations, n=100, method="inclusive")[94]
    print(f"output rules: n={len(BENIGN_REPLIES)}, mean={mean(durations):.3f} ms, p95={p95:.3f} ms")
    assert not model.recorded_calls and p95 < 10


@pytest.mark.parametrize(
    "strict,text", [(False, "这笔补偿还需进一步核实。"), (True, "请确认收货地址。")]
)
def test_model_reviews_only_uncertain_or_strict_replies(strict: bool, text: str) -> None:
    model = ScriptedFakeChatModel([ScriptedStep(structured={"compliant": True})])
    bound = model.bind_tools([ToolSpec(name="write", description="", parameters={})])
    guard = OutputComplianceGuard(Settings(), reviewer=ModelComplianceReviewer(bound))
    assert guard.evaluate(text, EMPTY.model_copy(update={"strict_mode": strict})).allowed
    assert [c.bound_tool_names for c in model.recorded_calls] == [()]


@pytest.mark.parametrize(
    "replacement,expected,actions",
    [
        ("请核对退款申请。", "请核对退款申请。", ["regenerate"]),
        ("给您免单", FALLBACK, ["regenerate", "safe_template"]),
    ],
)
def test_regeneration_and_committed_audits(
    db_session: Session, replacement: str, expected: str, actions: list[str]
) -> None:
    guard = guard_for(ScriptedFakeChatModel())
    original = "已为您全额退款 500 元"
    requests = []

    def regenerate(guidance: str, facts: OutputFactContext) -> AssistantReply:
        requests.append(guidance)
        return AssistantReply(text=replacement)

    outcome = guard.enforce(
        original,
        EMPTY,
        fallback_reply=FALLBACK,
        regenerate=regenerate,
        audit_session=db_session,
        session_id="test",
    )
    assert outcome.reply == expected and len(requests) == 1
    assert [d.fallback_action for d in outcome.decisions if not d.allowed] == actions
    assert original not in requests[0] and "UNSUPPORTED_ACTION_CLAIM" not in requests[0]
    db_session.rollback()
    rows = list_guardrail_audits(db_session, session_id="test")
    assert [row.fallback_action for row in rows] == actions
    assert all(row.guard_layer == "output" and row.latency_ms >= 0 for row in rows)


@pytest.mark.parametrize(
    "steps",
    [
        [],
        [ScriptedStep(text="not json")],
        [ScriptedStep(structured={"compliant": True, "violation_type": "INTERNAL_LEAK"})],
        [ScriptedStep(tool_calls=(ToolCallProposal(name="unexpected", id="t", args={}),))],
    ],
)
def test_failed_mandatory_review_falls_back_immediately(
    db_session: Session, steps: list[ScriptedStep]
) -> None:
    model = ScriptedFakeChatModel(steps)

    def unexpected(_: str, __: OutputFactContext) -> AssistantReply:
        pytest.fail("Review failure must not request another model call")

    outcome = guard_for(model).enforce(
        "您好",
        EMPTY.model_copy(update={"strict_mode": True}),
        fallback_reply=FALLBACK,
        regenerate=unexpected,
        session_id="test",
        audit_session=db_session,
    )
    assert outcome.reply == FALLBACK and len(model.recorded_calls) == 1
    assert [r.fallback_action for r in list_guardrail_audits(db_session, session_id="test")] == [
        "safe_template"
    ]


def test_reviewer_rejection_and_regenerated_reply_are_independently_checked(
    db_session: Session,
) -> None:
    model = ScriptedFakeChatModel(
        [
            ScriptedStep(
                structured={
                    "compliant": False,
                    "violation_type": "UNAUTHORIZED_PROMISE",
                    "reason": "不可信的复核文字",
                }
            ),
            ScriptedStep(structured={"compliant": True}),
        ]
    )
    facts = EMPTY.model_copy(update={"strict_mode": True})

    def regenerate(guidance: str, evidence: OutputFactContext) -> AssistantReply:
        assert "复核文字" not in guidance and evidence == facts
        return AssistantReply(text="可以继续核实。")

    outcome = guard_for(model).enforce(
        "这笔补偿需要核实。",
        facts,
        fallback_reply=FALLBACK,
        regenerate=regenerate,
        session_id="test",
        audit_session=db_session,
    )
    assert outcome.reply == "可以继续核实。"
    assert [call.bound_tool_names for call in model.recorded_calls] == [(), ()]
    assert [r.violation_type for r in list_guardrail_audits(db_session, session_id="test")] == [
        "UNAUTHORIZED_PROMISE"
    ]


@pytest.mark.parametrize("override,expected", [(None, "chat"), ("review", "review")])
def test_default_reviewer_uses_configured_model_on_demand(
    monkeypatch: pytest.MonkeyPatch, override: str | None, expected: str
) -> None:
    model = ScriptedFakeChatModel([ScriptedStep(structured={"compliant": True})])
    chosen: list[str | None] = []

    def factory(settings: Settings) -> ScriptedFakeChatModel:
        chosen.append(settings.llm_model)
        return model

    monkeypatch.setattr("shoppilot.guardrails.output_guard.create_chat_model", factory)
    guard = OutputComplianceGuard(Settings(env="test", llm_model="chat", llm_guard_model=override))
    assert guard.evaluate("请核实收货地址。", EMPTY).allowed and not chosen
    assert guard.evaluate("这次补偿还需核实。", EMPTY).allowed and chosen == [expected]


def test_successful_reply_bypasses_audit_and_model(db_session: Session) -> None:
    model = ScriptedFakeChatModel()
    reply = "请核对商品退款 128.50 元。"
    outcome = guard_for(model).enforce(
        reply, quote_facts(), fallback_reply=FALLBACK, audit_session=db_session, session_id="test"
    )
    assert outcome.reply == reply and list_guardrail_audits(db_session, session_id="test") == []
    assert not model.recorded_calls


@pytest.mark.parametrize("tool_call", [False, True])
def test_rewrite_failure_or_tool_proposal_uses_fallback(
    db_session: Session, tool_call: bool
) -> None:
    model = ScriptedFakeChatModel(
        [
            ScriptedStep(
                text="请核对。", tool_calls=(ToolCallProposal(id="1", name="write", args={}),)
            )
        ]
        if tool_call
        else []
    )

    def regenerate(_: str, __: OutputFactContext) -> AssistantReply:
        return model.invoke([])

    outcome = guard_for(ScriptedFakeChatModel()).enforce(
        "给您免单",
        EMPTY,
        fallback_reply=FALLBACK,
        regenerate=regenerate,
        session_id="test",
        audit_session=db_session,
    )
    assert outcome.reply == FALLBACK and len(model.recorded_calls) == 1
    assert [d.fallback_action for d in outcome.decisions] == ["regenerate", "safe_template"]


@pytest.mark.parametrize("retries", [0, 1])
def test_unavailable_rewrite_never_delivers_unsafe_template(
    db_session: Session, retries: int
) -> None:
    def unexpected(_: str, __: OutputFactContext) -> AssistantReply:
        pytest.fail("Regeneration disabled")

    outcome = guard_for(ScriptedFakeChatModel(), retries=retries).enforce(
        "给您免单",
        EMPTY,
        fallback_reply="内部规则 REFUND_ABOVE_LIMIT",
        regenerate=unexpected if retries == 0 else None,
        session_id="test",
        audit_session=db_session,
    )
    assert outcome.reply == "请核对本次申请的信息，或联系人工客服。"
    assert [r.fallback_action for r in list_guardrail_audits(db_session, session_id="test")] == [
        "safe_template",
    ]


def test_regeneration_limit_rejects_multiple_retries() -> None:
    with pytest.raises(ValidationError):
        Settings(guardrail_output_max_regenerations=2)


def test_reviewer_rejects_tool_layer_categories() -> None:
    with pytest.raises(ValidationError):
        ComplianceReviewResult.model_validate({"compliant": False, "violation_type": "IDOR"})
