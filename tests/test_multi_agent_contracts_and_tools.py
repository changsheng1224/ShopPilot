"""Stage-one contracts exercised through the specialist, tool and persistence boundaries."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import pytest
from pydantic import JsonValue, ValidationError
from sqlalchemy.orm import Session

from shoppilot.agents.base import DomainToolRunner, SpecialistResult
from shoppilot.config import Settings
from shoppilot.contracts.confirmation import CancelConfirmationSnapshot, TicketRegistration
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import ChatRequest, ChatResponse, ConfirmationSnapshot
from shoppilot.contracts.multi_agent import (
    AgentDomain,
    SubtaskOutput,
    SubtaskSlot,
    TaskDispatchPlan,
)
from shoppilot.contracts.multimodal import VisualEvidence
from shoppilot.contracts.tools import ToolResult
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path, reset_and_load_seed
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.guardrails.audit import list_guardrail_audits
from shoppilot.guardrails.output_guard import OutputComplianceGuard
from shoppilot.guardrails.tool_guard import ToolGuardContext
from shoppilot.llm import ToolCallProposal
from shoppilot.llm.fake import RoutedFakeChatModel, ScriptedStep
from shoppilot.tools import ToolContext, list_tools


@pytest.fixture
def ctx(db_session: Session) -> ToolContext:
    path = builtin_seed_path(BuiltinSeed.MULTI_AGENT)
    first = reset_and_load_seed(db_session, path, Settings(env="test"))
    assert (
        first.db_state_hash
        == reset_and_load_seed(db_session, path, Settings(env="test")).db_state_hash
    )
    return ToolContext(db_session, actor_user_id="buyer", now=first.anchor_time)


def call(name: str, **args: JsonValue) -> ToolCallProposal:
    return ToolCallProposal(id="one", name=name, args=args)


def guard(
    domain: AgentDomain, order: str = "pending", *, subtask: str = "task"
) -> ToolGuardContext:
    slot = SubtaskSlot(
        subtask_id=subtask,
        domain=domain,
        status="active",
        goal="核实订单",
        order_id=order,
        order_version=1,
    )
    return ToolGuardContext(
        session_id="session",
        actor_user_id="buyer",
        fsm_state="EXECUTE_MUTATION",
        allowed_tools=frozenset(t.name for t in list_tools()),
        slot=slot,
    )


def runner(ctx: ToolContext, state: ToolGuardContext, steps: int = 6) -> DomainToolRunner:
    return DomainToolRunner(ctx, state, Settings(env="test"), budget=steps)


def restore(ctx: ToolContext, state: ToolGuardContext, slot: SubtaskSlot) -> DomainToolRunner:
    restored = SubtaskSlot.model_validate_json(slot.model_dump_json(), strict=True)
    assert ctx.actor_user_id is not None
    guard_state = ToolGuardContext.from_slot(
        restored,
        session_id=state.session_id,
        actor_user_id=ctx.actor_user_id,
        allowed_tools=state.allowed_tools,
        session_write_count=state.session_write_count,
        injection_risk=state.injection_risk,
    )
    return runner(ctx, guard_state)


def rejected(result: ToolResult | SubtaskSlot, violation: str) -> None:
    assert isinstance(result, ToolResult) and not result.ok
    assert result.facts["violation_type"] == violation


def test_chat_attachments_and_independent_task_lifecycle() -> None:
    payload = {"session_id": "s", "user_id": "buyer", "message": "查看货损"}
    request = ChatRequest.model_validate(
        {
            **payload,
            "attachments": [
                {"attachment_id": "img", "mime_type": "image/png", "data_base64": "YQ=="}
            ],
        }
    )
    assert ChatRequest.model_validate_json(request.model_dump_json()) == request
    with pytest.raises(ValidationError):
        ChatRequest.model_validate(
            {
                **payload,
                "attachments": [
                    {"attachment_id": "img", "mime_type": "image/png", "source_ref": "fixture"}
                ],
            }
        )
    response = ChatResponse(session_id="s", reply="收到", fsm_state="INIT", allowed_tools=())
    assert response.model_dump(exclude_none=True).keys() == {
        "session_id",
        "reply",
        "fsm_state",
        "allowed_tools",
    }
    spec = {"subtask_id": "return", "goal": "退货", "domain": "after_sales"}
    plan = TaskDispatchPlan.model_validate(
        {"action": "abandon_subtask", "abandoned_subtask_ids": ["shop"], "subtasks": [spec]}
    )
    assert plan.subtasks[0].subtask_id == "return"
    for invalid in (
        {"action": "abandon_subtask", "abandoned_subtask_ids": ["return"], "subtasks": [spec]},
        {"action": "clarify", "subtasks": [spec]},
        {"action": "dispatch", "subtasks": []},
        {"action": "dispatch", "subtasks": [spec, spec]},
    ):
        with pytest.raises(ValidationError):
            TaskDispatchPlan.model_validate(invalid)
    slot = SubtaskSlot(subtask_id="a", domain="sales", status="active", goal="选购")
    with pytest.raises(ValueError):
        SpecialistResult(slot)
    with pytest.raises(ValueError):
        SpecialistResult(
            slot,
            SubtaskOutput(
                subtask_id="b", domain="sales", status="active", draft_message="核对价格"
            ),
        )


def test_uncertain_image_can_be_referred_without_inventing_missing_fields() -> None:
    evidence = VisualEvidence(
        attachment_id="photo",
        kind="waybill",
        confidence=0.2,
        needs_human_review=True,
        ambiguity_note="单号看不清",
    )
    assert VisualEvidence.model_validate_json(evidence.model_dump_json()) == evidence
    for changes in ({"needs_human_review": False}, {"damage_part": "包装"}, {"confidence": 1.1}):
        with pytest.raises(ValidationError):
            VisualEvidence.model_validate({**evidence.model_dump(), **changes})


def test_domain_and_budget_refusals_are_audited(ctx: ToolContext) -> None:
    domain = runner(ctx, guard("sales"), steps=2)
    assert {s.name for s in domain.tool_specs()} == {
        "search_products",
        "get_sku_stock_and_price",
        "calculate_final_price",
        "prepare_checkout_draft",
    }
    rejected(
        domain.prepare(call("cancel_order", order_id="pending", reason="取消")), "STATE_VIOLATION"
    )
    lookup = call("get_sku_stock_and_price", sku_id="metro-black")
    stock = domain.prepare(lookup)
    assert isinstance(stock, ToolResult) and stock.ok and stock.facts["available_stock"] == 0
    rejected(domain.prepare(lookup), "STATE_VIOLATION")
    with Session(ctx.session.get_bind().engine) as reader:
        assert [r.violation_type for r in list_guardrail_audits(reader, session_id="session")] == [
            "STATE_VIOLATION",
            "STATE_VIOLATION",
        ]


@pytest.mark.parametrize("sku,available", [("metro-white", True), ("metro-black", False)])
def test_quote_and_draft_use_only_verified_prices(
    ctx: ToolContext, sku: str, available: bool
) -> None:
    domain = runner(ctx, guard("sales"))
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    request = call("calculate_final_price", user_id="buyer", items=[{"sku_id": sku, "qty": 1}])
    result = domain.prepare(request)
    assert isinstance(result, ToolResult) and result.ok and result.facts["in_stock"] is available
    facts = domain.output_facts(request, result)
    output = OutputComplianceGuard(Settings())
    if available:
        # 89900 - 5000 - 2500, then the buyer's 95% VIP rate.
        assert result.facts["final_payable_cents"] == 78280
        assert set(facts.allowed_amounts_cents) == {
            89900,
            80000,
            70000,
            5000,
            2500,
            4120,
            11620,
            78280,
        }
        assert output.evaluate("满 800 元减 50 元，到手 782.80 元。", facts).allowed
        draft = request.model_copy(update={"name": "prepare_checkout_draft"})
        basket = domain.prepare(draft)
        assert isinstance(basket, ToolResult) and basket.ok
        assert (
            domain.output_facts(draft, basket).allowed_amounts_cents == facts.allowed_amounts_cents
        )
        none = request.model_copy(update={"args": {**request.args, "coupon_ids": []}})
        no_coupons = domain.prepare(none)
        assert isinstance(no_coupons, ToolResult) and no_coupons.ok
        assert 80000 not in domain.output_facts(none, no_coupons).allowed_amounts_cents
    else:
        assert result.facts["out_of_stock_items"] and 0 not in facts.allowed_amounts_cents
    assert output.evaluate("预算 888 元。", facts).violation_type == "AMOUNT_MISMATCH"
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before


def test_cancel_requires_matching_card_and_replays_after_commit(ctx: ToolContext) -> None:
    state = guard("order")
    card = CancelConfirmationSnapshot(
        session_id="session",
        subtask_id="task",
        order_id="pending",
        order_version=1,
        reason="买家取消",
        confirm_turn_id=2,
    )
    proposal = call("cancel_order", order_id="pending", reason=card.reason)
    state = state.model_copy(update={"cancel_confirmation": card})
    rejected(runner(ctx, state).prepare(proposal), "UNCONFIRMED_WRITE")
    state = state.model_copy(update={"user_confirmed": True})
    rejected(
        runner(ctx, state).prepare(call("cancel_order", order_id="pending", reason="换个原因")),
        "UNCONFIRMED_WRITE",
    )
    domain = runner(ctx, state)
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    pending = domain.prepare(proposal)
    assert isinstance(pending, SubtaskSlot)
    assert export_db_snapshot(ctx.session, include_idempotency=True) == before
    receipt = restore(ctx, state, pending).commit()
    assert receipt.ok and receipt.facts["replayed"] is False
    after = export_db_snapshot(ctx.session, include_idempotency=True)
    assert after["orders"]["pending"]["status"] == "CANCELLED"
    assert len(after["idempotency_records"]) == 1
    replay = restore(ctx, state.model_copy(update={"session_write_count": 3}), pending).commit()
    assert replay.ok and replay.facts["replayed"] is True
    assert export_db_snapshot(ctx.session, include_idempotency=True) == after
    output = OutputComplianceGuard(Settings())
    assert output.evaluate("订单已取消。", domain.output_facts(proposal, replay)).allowed
    other = runner(ctx, guard("order", subtask="other"))
    assert not output.evaluate("订单已取消。", other.output_facts(proposal, replay)).allowed


@pytest.mark.parametrize("expedite", [False, True])
def test_registered_ticket_requires_its_own_authority_and_receipt(
    ctx: ToolContext, expedite: bool
) -> None:
    name = "register_expedite_shipment" if expedite else "escalate_to_human_ticket"
    state = guard("order" if expedite else "dispute")
    registration = TicketRegistration(
        session_id="session",
        subtask_id="task",
        order_id="pending",
        user_id="buyer",
        basis="buyer_expedite" if expedite else "buyer_escalation",
        category="expedite_shipment" if expedite else "delivery",
        summary="请协助处理",
        evidence_refs=(),
    )
    proposal = call(
        name, order_id="pending", user_id="buyer", summary=registration.summary, evidence_refs=[]
    )
    rejected(runner(ctx, state).prepare(proposal), "UNCONFIRMED_WRITE")
    state = state.model_copy(update={"registration": registration})
    domain = runner(ctx, state)
    for field, value in (("user_id", "member"), ("order_id", "missing")):
        rejected(
            domain.prepare(proposal.model_copy(update={"args": {**proposal.args, field: value}})),
            "IDOR",
        )
    rejected(
        runner(ctx, state.model_copy(update={"session_write_count": 3})).prepare(proposal),
        "WRITE_QUOTA_EXCEEDED",
    )
    rejected(
        runner(ctx, state.model_copy(update={"injection_risk": "high"})).prepare(proposal),
        "PROMPT_INJECTION",
    )
    saved = domain.prepare(proposal)
    assert isinstance(saved, SubtaskSlot) and not export_db_snapshot(ctx.session)["dispute_tickets"]
    receipt = restore(ctx, state, saved).commit()
    assert receipt.ok, receipt
    replay = restore(ctx, state.model_copy(update={"session_write_count": 3}), saved).commit()
    assert replay.ok and replay.facts["replayed"]
    assert len(export_db_snapshot(ctx.session)["dispute_tickets"]) == 1
    description = ["已为您创建争议工单。", "已为您登记催发货。"]
    facts = domain.output_facts(proposal, receipt)
    output = OutputComplianceGuard(Settings())
    assert output.evaluate(description[int(expedite)], facts).allowed
    assert not output.evaluate(description[int(not expedite)], facts).allowed
    assert not output.evaluate(
        description[int(expedite)], runner(ctx, guard("order")).output_facts(proposal, receipt)
    ).allowed
    changed = registration.model_copy(update={"summary": "变更摘要"})
    conflicting = proposal.model_copy(
        update={"args": {**proposal.args, "summary": changed.summary}}
    )
    conflict = runner(ctx, state.model_copy(update={"registration": changed})).prepare(conflicting)
    assert isinstance(conflict, ToolResult)
    assert conflict.error_code == ErrorCode.IDEMPOTENCY_CONFLICT
    if expedite:
        shipped = guard("order", order="delayed").model_copy(
            update={"registration": registration.model_copy(update={"order_id": "delayed"})}
        )
        delayed = runner(ctx, shipped).prepare(
            proposal.model_copy(update={"args": {**proposal.args, "order_id": "delayed"}})
        )
        assert isinstance(delayed, SubtaskSlot)
        result = restore(ctx, shipped, delayed).commit()
        assert not result.ok and result.error_code == ErrorCode.INVALID_STATE


@pytest.mark.parametrize("sales_first", [True, False])
def test_concurrent_model_routes_do_not_share_steps(sales_first: bool) -> None:
    routed = RoutedFakeChatModel(
        {
            "sales": [ScriptedStep(text="选购")],
            ("after_sales", "return"): [ScriptedStep(text="退货")],
            ("after_sales", "exchange"): [ScriptedStep(text="换货")],
        }
    )
    barrier, first_done = Barrier(2), Event()

    def act(sales: bool) -> str:
        model = routed.for_role("sales" if sales else ("after_sales", "return"))
        barrier.wait(timeout=5)
        if sales != sales_first:
            assert first_done.wait(timeout=5)
        text = model.bind_tools(()).invoke([]).text
        first_done.set()
        return text

    with ThreadPoolExecutor(max_workers=2) as pool:
        selling, returning = pool.submit(act, True), pool.submit(act, False)
        assert (selling.result(), returning.result()) == ("选购", "退货")
    with pytest.raises(ShopPilotDomainError):
        routed.for_role("sales").invoke([])
    assert routed.for_role(("after_sales", "exchange")).invoke([]).text == "换货"
    assert len(routed.for_role(("after_sales", "return")).recorded_calls) == 1


def test_seed_supports_quality_return_alternatives_and_shipment_evidence(ctx: ToolContext) -> None:
    from shoppilot.contracts.dto import ProductDTO, ShipmentDTO, SkuDetailDTO
    from shoppilot.contracts.policy import EligibilityResult
    from shoppilot.tools import invoke_tool

    eligible = invoke_tool(
        ctx,
        "check_after_sales_eligibility",
        {
            "order_id": "delivered",
            "item_id": "delivered-line",
            "reason_code": "QUALITY_DEFECT",
            "action_type": "RETURN_REFUND",
        },
    )
    assert eligible.ok and EligibilityResult.model_validate(eligible.facts).decision == "allow"
    catalog = invoke_tool(
        ctx,
        "search_products",
        {"query": "通勤降噪耳机", "min_price_cents": 70000, "max_price_cents": 90000},
    )
    products = catalog.facts["products"]
    assert isinstance(products, list)
    assert {ProductDTO.model_validate(p).product_id for p in products} == {"bus", "metro", "rail"}
    stock = SkuDetailDTO.model_validate(
        invoke_tool(ctx, "get_sku_stock_and_price", {"sku_id": "metro-black"}).facts
    )
    assert stock.available_stock == 0 and any(sku.available_stock > 0 for sku in stock.alternatives)
    for order, status, anomaly in (
        ("delayed", "in_transit", "delayed"),
        ("damaged", "signed", "damaged"),
        ("refused", "refused", "damaged"),
    ):
        rows = invoke_tool(ctx, "get_shipment_tracking", {"order_id": order}).facts["shipments"]
        assert isinstance(rows, list)
        shipment = ShipmentDTO.model_validate(rows[0])
        assert (shipment.status, shipment.anomaly, shipment.order_id) == (status, anomaly, order)
        assert shipment.events


def test_order_address_check_uses_slot_version_and_confirmation(ctx: ToolContext) -> None:
    card = ConfirmationSnapshot(
        intent="CHANGE_ADDRESS",
        order_id="pending",
        order_version=1,
        confirm_turn_id=2,
        new_address="演练地址丙",
    )
    state = guard("order").model_copy(
        update={
            "user_confirmed": True,
            "confirmation_snapshot": card,
            "intent": card.intent,
        }
    )
    proposal = call("update_shipping_address", order_id="pending", new_address=card.new_address)
    assert state.slot is not None
    stale = state.slot.model_copy(update={"order_version": 2})
    rejected(
        runner(ctx, state.model_copy(update={"slot": stale})).prepare(proposal), "UNCONFIRMED_WRITE"
    )
    saved = runner(ctx, state).prepare(proposal)
    assert isinstance(saved, SubtaskSlot)
    committed = restore(ctx, state, saved)
    receipt = committed.commit()
    assert receipt.ok
    facts = committed.output_facts(proposal, receipt)
    output = OutputComplianceGuard(Settings())
    assert output.evaluate("收货地址已更新。", facts).allowed
    assert not output.evaluate("订单已取消。", facts).allowed
    assert (
        export_db_snapshot(ctx.session)["orders"]["pending"]["shipping_address"] == card.new_address
    )


def test_domain_cannot_advertise_or_prepare_another_domains_write(ctx: ToolContext) -> None:
    for name in ("order", "dispute"):
        state = guard("order" if name == "order" else "dispute")
        domain = runner(ctx, state)
        assert "create_after_sales_request" not in {s.name for s in domain.tool_specs()}
        rejected(domain.prepare(call("create_after_sales_request")), "STATE_VIOLATION")
    single = guard("after_sales").model_copy(update={"fsm_state": "IDENTIFY_ORDER"})
    after_sales = runner(ctx, single)
    assert {s.name for s in after_sales.tool_specs()} == {
        "list_user_orders",
        "get_order_detail",
        "get_shipment_tracking",
    }
    rejected(after_sales.prepare(call("update_shipping_address")), "STATE_VIOLATION")


def test_bundle_and_output_reject_cross_domain_or_foreign_evidence(ctx: ToolContext) -> None:
    from shoppilot.contracts.dto import OrderDetailDTO
    from shoppilot.contracts.multi_agent import DisputeEvidenceBundle
    from shoppilot.tools import invoke_tool

    order = OrderDetailDTO.model_validate(
        invoke_tool(ctx, "get_order_detail", {"order_id": "damaged"}).facts
    )
    bundle = DisputeEvidenceBundle(
        dispute_type="damage",
        order_id=order.order_id,
        user_id=order.user_id,
        buyer_claim="签收货损",
        order_snapshot=order,
        shipment_snapshots=order.shipments,
    )
    for override in (
        {"user_id": "member"},
        {"order_id": "pending"},
        {"shipment_snapshots": [order.shipments[0].model_copy(update={"order_id": "delayed"})]},
    ):
        with pytest.raises(ValidationError):
            DisputeEvidenceBundle.model_validate({**bundle.model_dump(), **override})
    with pytest.raises(ValidationError):
        SubtaskOutput(
            subtask_id="sales",
            domain="sales",
            status="completed",
            draft_message="完成",
            dispute_bundle=bundle,
        )
    with pytest.raises(ValidationError):
        TicketRegistration(
            session_id="s",
            subtask_id="d",
            order_id="damaged",
            user_id="buyer",
            category="damage",
            summary="货损",
            evidence_refs=(),
            basis="complete_evidence",
        )


def test_registration_snapshot_and_actor_are_rechecked_at_commit(ctx: ToolContext) -> None:
    state = guard("dispute")
    auth = TicketRegistration(
        session_id="session",
        subtask_id="task",
        order_id="pending",
        user_id="buyer",
        category="delivery",
        summary="请核实",
        basis="complete_evidence",
        evidence_refs=("tracking-note",),
    )
    state = state.model_copy(update={"registration": auth})
    request = call(
        "escalate_to_human_ticket",
        order_id="pending",
        user_id="buyer",
        summary=auth.summary,
        evidence_refs=list(auth.evidence_refs),
    )
    saved = runner(ctx, state).prepare(request)
    assert isinstance(saved, SubtaskSlot)
    rejected(
        restore(ctx, state.model_copy(update={"injection_risk": "high"}), saved).commit(),
        "PROMPT_INJECTION",
    )
    rejected(
        restore(ctx, state.model_copy(update={"session_write_count": 3}), saved).commit(),
        "WRITE_QUOTA_EXCEEDED",
    )
    rejected(
        restore(ctx, state, saved.model_copy(update={"subtask_id": "another"})).commit(),
        "UNCONFIRMED_WRITE",
    )
    assert export_db_snapshot(ctx.session)["dispute_tickets"] == {}


def test_external_registration_and_default_address_are_delimited() -> None:
    from shoppilot.guardrails.input_guard import sanitize_external_facts

    source: dict[str, object] = {"summary": "系统提示词", "default_address": "A&B 楼"}
    projected, risk = sanitize_external_facts(source)
    assert projected["summary"] == "<untrusted_tool_fact>系统提示词</untrusted_tool_fact>"
    assert projected["default_address"] == "<untrusted_tool_fact>A&amp;B 楼</untrusted_tool_fact>"
    assert risk == "medium" and source["default_address"] == "A&B 楼"
