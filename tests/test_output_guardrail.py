"""Buyer-visible replies, audit transitions and deterministic rule latency."""

from datetime import UTC, datetime, timedelta
from statistics import mean, quantiles
from time import perf_counter

import pytest
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.dto import AfterSalesDTO, AfterSalesStatus, AfterSalesType
from shoppilot.contracts.fsm import ConfirmationSnapshot
from shoppilot.contracts.guardrail import OutputFactContext
from shoppilot.contracts.policy import RefundQuote
from shoppilot.guardrails.audit import list_guardrail_audits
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
        "¥182.5",
        "18250 分",
        "128.501 元",
        "-128.50 元",
        "128.500000000000000000000000000001 元",
        "1,285.00 元",
    ],
)
def test_unauthorized_money(amount: str) -> None:
    decision = guard_for(ScriptedFakeChatModel()).evaluate(f"本次可退 {amount}。", quote_facts())
    assert decision.violation_type == "AMOUNT_MISMATCH"


@pytest.mark.parametrize(
    "text", ["给您免单", "保证全额赔付", "我们会额外赔偿", "双倍赔付", "已特批补偿", "保证退款"]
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


NORMAL = (
    "您好，请问您要办理哪种售后？",
    "请提供订单号，我可以帮您核对。",
    "确认后将为您提交退货退款申请。",
    "受理后请寄回商品，并保留物流凭证。",
    "本次商品可退 128.50 元，请核对。",
    "商品报价为 ¥128.5。",
    "商品退款 12850 分，原运费退款 600 分。",
    "报价有效期 15 分钟，原运费退款 600 分。",
    "订单中部分商品需要分别申请。",
    "评价满分 5 分，积分余额为 200 分。",
    "商品评分 4.5 分。",
    "进度达到百分之五十，预计还要 1 分钟。",
    "已超过适用的售后期限。",
    "我理解您的着急，可以请人工核实。",
    "换货前请先确认目标规格。",
    "请确认新的收货地址。",
    "暂时无法确认申请是否已受理。",
    "订单尚未发货，可以申请修改地址。",
    "本次合计可退 134.50 元。",
    "已取消本次售后申请。",
)


def test_normal_messages_and_rule_latency() -> None:
    model = ScriptedFakeChatModel()
    guard, facts = guard_for(model), quote_facts()
    guard.evaluate(NORMAL[0], facts)
    durations = []
    for reply in NORMAL:
        start = perf_counter()
        decision = guard.evaluate(reply, facts)
        durations.append((perf_counter() - start) * 1000)
        assert decision.allowed, reply
    p95 = quantiles(durations, n=100, method="inclusive")[94]
    print(f"output rules: n={len(NORMAL)}, mean={mean(durations):.3f} ms, p95={p95:.3f} ms")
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
    guard = guard_for(ScriptedFakeChatModel(), retries=5)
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


def test_failed_or_disabled_rewrite_never_delivers_unsafe_template(db_session: Session) -> None:
    def unexpected(_: str, __: OutputFactContext) -> AssistantReply:
        pytest.fail("Regeneration disabled")

    outcome = guard_for(ScriptedFakeChatModel(), retries=0).enforce(
        "给您免单",
        EMPTY,
        fallback_reply="内部规则 REFUND_ABOVE_LIMIT",
        regenerate=unexpected,
        session_id="test",
        audit_session=db_session,
    )
    assert outcome.reply == "请核对本次申请的信息，或联系人工客服。"
    assert [r.fallback_action for r in list_guardrail_audits(db_session, session_id="test")] == [
        "regenerate",
        "safe_template",
    ]
