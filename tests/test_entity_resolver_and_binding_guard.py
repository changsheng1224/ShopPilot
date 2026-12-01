"""Fuzzy order binding and the write lock that refuses a different owned order."""

from datetime import datetime

import pytest
from pydantic import JsonValue
from sqlalchemy.orm import Session

from shoppilot.agents.base import DomainToolRunner
from shoppilot.config import Settings
from shoppilot.contracts.common import AgentDomain
from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.guardrail import InjectionRisk
from shoppilot.contracts.multi_agent import SubtaskSlot
from shoppilot.contracts.task_stack import EntityBinding, EntityClues
from shoppilot.contracts.tool_scope import DOMAIN_ALLOWED_TOOLS
from shoppilot.contracts.tools import ToolResult
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path, reset_and_load_seed
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.graphs.guards import GuardState
from shoppilot.graphs.tool_binder import StateToolBinder
from shoppilot.guardrails.audit import list_guardrail_audits
from shoppilot.guardrails.input_guard import InputGuard
from shoppilot.guardrails.tool_guard import ToolGuardContext, ToolGuardrailMiddleware
from shoppilot.llm import ToolCallProposal
from shoppilot.services.queries_orders import list_user_order_candidates
from shoppilot.state.entity_resolver import (
    DEFER_TO_DOMAIN,
    VERIFY_ORDER,
    AmbiguousResolution,
    BoundResolution,
    EntityResolver,
    ResolveRequest,
    UnresolvedResolution,
)
from shoppilot.tools import ToolContext

CLAIM = "create_after_sales_request"
BLACK = EntityBinding(
    order_id="earbuds-black",
    item_id="buds-line",
    sku_id="buds-black",
    product_id="buds",
    shop_id="audio",
    order_version=1,
    binding_source="explicit_id",
)


@pytest.fixture
def anchored(db_session: Session) -> tuple[ToolContext, datetime]:
    seed = reset_and_load_seed(
        db_session, builtin_seed_path(BuiltinSeed.MULTI_ORDER), Settings(env="test")
    )
    context = ToolContext(db_session, now=seed.anchor_time, actor_user_id="buyer")
    return context, seed.anchor_time


def _resolve(
    session: Session, moment: datetime, message: str, **extra: object
) -> BoundResolution | AmbiguousResolution | UnresolvedResolution:
    payload: dict[str, object] = {
        "user_id": "buyer",
        "message": message,
        "frame_id": "frame",
        "domain": "after_sales",
        "scope": "item",
        "now": moment,
    }
    payload.update(extra)
    request = ResolveRequest.model_validate(payload)
    before = export_db_snapshot(session, include_idempotency=True)
    found = EntityResolver(session).resolve(request)
    assert export_db_snapshot(session, include_idempotency=True) == before
    return found


def _claim(order_id: str, item_id: str) -> dict[str, JsonValue]:
    return {
        "order_id": order_id,
        "item_id": item_id,
        "reason": "不想要了",
        "reason_code": "NO_REASON",
        "refund_cents": 100,
        "shipping_refund_cents": 0,
        "after_sales_type": "RETURN_REFUND",
    }


def _domain(tool: str) -> AgentDomain:
    if tool == "escalate_to_human_ticket":
        return "dispute"
    if tool == CLAIM:
        return "after_sales"
    return "order"


def _guard(
    binding: EntityBinding | None = BLACK, *, pending: bool = False, tool: str = CLAIM
) -> ToolGuardContext:
    domain = _domain(tool)
    return ToolGuardContext(
        session_id="case",
        fsm_state="EXECUTE_MUTATION" if domain == "after_sales" else "INIT",
        intent="RETURN_REFUND" if domain == "after_sales" else None,
        actor_user_id="buyer",
        allowed_tools=frozenset({tool, "get_order_detail"}),
        slot=SubtaskSlot(subtask_id="task", domain=domain, status="active", goal="办理"),
        active_binding=binding,
        pending_disambiguation=pending,
    )


def test_explicit_order_lookup_ignores_the_newest_page_limit(
    anchored: tuple[ToolContext, datetime],
) -> None:
    session = anchored[0].session
    page = list_user_order_candidates(session, "buyer", limit=1)
    assert "earbuds-black" not in {row.order_id for row in page}
    direct = list_user_order_candidates(session, "buyer", order_id="earbuds-black", limit=1)
    assert [row.item_id for row in direct] == ["buds-line"]


def test_two_headphones_require_a_choice_and_the_choice_binds_that_item(
    anchored: tuple[ToolContext, datetime],
) -> None:
    context, moment = anchored
    found = _resolve(context.session, moment, "退掉耳机")
    assert isinstance(found, AmbiguousResolution)
    assert {option.order_id for option in found.card.options} == {"earbuds-black", "headset-white"}
    assert found.card.prompt == "请选择要办理的订单"
    chosen = found.card.options[1]
    selected = _resolve(
        context.session,
        moment,
        "2",
        pending_card=found.card.model_dump(mode="json"),
    )
    assert isinstance(selected, BoundResolution)
    assert selected.binding.order_id == chosen.order_id
    assert selected.binding.item_id == chosen.item_id
    assert selected.binding.confirmed_by_user is True
    assert selected.binding.binding_source == "disambiguation"
    by_color = _resolve(
        context.session,
        moment,
        "黑色",
        pending_card=found.card.model_dump(mode="json"),
    )
    assert isinstance(by_color, BoundResolution)
    assert (by_color.binding.order_id, by_color.binding.item_id) == ("earbuds-black", "buds-line")
    by_id = _resolve(
        context.session,
        moment,
        "就这个",
        pending_card=found.card.model_dump(mode="json"),
        clues={"selected_option_id": found.card.options[0].option_id},
    )
    assert isinstance(by_id, BoundResolution)
    assert by_id.binding.item_id == found.card.options[0].item_id
    assert by_id.binding.confirmed_by_user is True


def test_unique_color_exact_id_and_entry_bind_without_picking_the_newest_order(
    anchored: tuple[ToolContext, datetime],
) -> None:
    context, moment = anchored
    colored = _resolve(context.session, moment, "退掉黑色耳机")
    assert isinstance(colored, BoundResolution)
    assert colored.binding.binding_source == "inferred_unique"
    assert colored.binding.confirmed_by_user is False
    assert (colored.binding.order_id, colored.binding.item_id) == ("earbuds-black", "buds-line")
    assert "通勤入耳耳机" in colored.summary and "earbuds-black" in colored.summary
    named = _resolve(context.session, moment, "退掉订单 earbuds-black")
    assert isinstance(named, BoundResolution)
    assert named.binding.binding_source == "explicit_id"
    assert named.binding.item_id == "buds-line"
    entered = _resolve(
        context.session,
        moment,
        "我要退货",
        entry={"entry_type": "order", "order_id": "earbuds-black"},
    )
    assert isinstance(entered, BoundResolution)
    assert entered.binding.binding_source == "entry_context"
    assert entered.binding.order_id == "earbuds-black"
    named_over_entry = _resolve(
        context.session,
        moment,
        "先查一下订单 transit-bank 的物流",
        entry={"entry_type": "order", "order_id": "earbuds-black"},
        scope="order",
        domain="order",
    )
    assert isinstance(named_over_entry, BoundResolution)
    assert named_over_entry.binding.order_id == "transit-bank"
    filtered = _resolve(
        context.session,
        moment,
        "查充电宝物流",
        entry={"entry_type": "order", "order_id": "earbuds-black"},
        clues={"product_keyword": "充电宝"},
        scope="order",
        domain="order",
    )
    assert isinstance(filtered, AmbiguousResolution)
    assert {option.order_id for option in filtered.card.options} == {"transit-bank", "pending-kit"}


def test_foreign_order_and_missing_reference_do_not_guess_or_leak(
    anchored: tuple[ToolContext, datetime],
) -> None:
    context, moment = anchored
    foreign = _resolve(context.session, moment, "请退 member-order")
    assert isinstance(foreign, UnresolvedResolution)
    assert foreign.message == VERIFY_ORDER
    assert "member-order" not in foreign.message and "member-line" not in foreign.message
    assert foreign.defer is False
    greeting = _resolve(context.session, moment, "你好，在吗")
    assert isinstance(greeting, UnresolvedResolution)
    assert greeting.defer is True and greeting.message == DEFER_TO_DOMAIN


def test_dirty_clues_degrade_safely_and_conflicts_are_not_silently_resolved(
    anchored: tuple[ToolContext, datetime],
) -> None:
    context, moment = anchored
    blanks = {name: None for name in EntityClues.model_fields}
    card = _resolve(context.session, moment, "退掉耳机", raw_clues=blanks)
    assert isinstance(card, AmbiguousResolution)
    assert {option.order_id for option in card.card.options} == {"earbuds-black", "headset-white"}
    empties = {name: "" for name in EntityClues.model_fields}
    again = _resolve(context.session, moment, "退掉耳机", raw_clues=empties)
    assert isinstance(again, AmbiguousResolution)
    fenced = """```json
{"product_keyword": "耳机。", "explicit_order_id": ""}
```"""
    fenced_card = _resolve(context.session, moment, "退掉耳机", raw_clues=fenced)
    assert isinstance(fenced_card, AmbiguousResolution)
    punctuated = _resolve(
        context.session,
        moment,
        "退掉耳机。黑　色",
        raw_clues={"product_keyword": "耳机。", "spec_keyword": "黑　色"},
    )
    assert isinstance(punctuated, BoundResolution)
    assert punctuated.binding.order_id == "earbuds-black"
    guessed = _resolve(
        context.session,
        moment,
        "退掉头戴",
        raw_clues={"explicit_order_id": "earbuds-black", "product_keyword": "头戴"},
    )
    assert isinstance(guessed, BoundResolution)
    assert guessed.binding.order_id == "headset-white"
    assert guessed.binding.binding_source == "inferred_unique"
    conflict = _resolve(
        context.session,
        moment,
        "退掉 earbuds-black 的头戴",
        raw_clues={"explicit_order_id": "earbuds-black", "product_keyword": "头戴"},
    )
    assert isinstance(conflict, AmbiguousResolution)
    assert {option.order_id for option in conflict.card.options} == {
        "earbuds-black",
        "headset-white",
    }


def test_time_shop_scope_and_frame_reference_follow_the_buyer_not_recency(
    anchored: tuple[ToolContext, datetime],
) -> None:
    context, moment = anchored
    yesterday = _resolve(
        context.session,
        moment,
        "退掉昨天的耳机",
        clues={"product_keyword": "耳机", "time_hint": "yesterday"},
    )
    assert isinstance(yesterday, BoundResolution)
    assert yesterday.binding.order_id == "headset-white"
    cross_shop = _resolve(
        context.session,
        moment,
        "查一下 transit-bank",
        scope="order",
        domain="order",
        entry={"entry_type": "shop", "shop_id": "audio"},
    )
    assert isinstance(cross_shop, BoundResolution)
    assert cross_shop.binding.order_id == "transit-bank"
    assert cross_shop.binding.binding_source == "explicit_id"
    preferred = _resolve(
        context.session,
        moment,
        "耳机充电宝",
        entry={"entry_type": "shop", "shop_id": "audio"},
    )
    assert isinstance(preferred, AmbiguousResolution)
    assert {option.order_id for option in preferred.card.options} == {
        "earbuds-black",
        "headset-white",
    }
    order_level = _resolve(
        context.session, moment, "办理 pending-kit", scope="order", domain="order"
    )
    assert isinstance(order_level, BoundResolution)
    assert order_level.binding.order_id == "pending-kit" and order_level.binding.item_id is None
    item_level = _resolve(context.session, moment, "办理 pending-kit")
    assert isinstance(item_level, AmbiguousResolution)
    assert {option.item_id for option in item_level.card.options} == {"kit-bank", "kit-cable"}
    resumed = _resolve(
        context.session,
        moment,
        "继续办",
        current_binding=BLACK.model_dump(mode="json"),
    )
    assert isinstance(resumed, BoundResolution)
    assert resumed.binding == BLACK
    switched = _resolve(
        context.session,
        moment,
        "继续办黑色耳机",
        current_binding=EntityBinding(
            order_id="headset-white",
            item_id="headset-line",
            order_version=1,
            binding_source="explicit_id",
        ).model_dump(mode="json"),
    )
    assert isinstance(switched, BoundResolution)
    assert switched.binding.order_id == "earbuds-black"


def test_risky_catalog_text_marks_the_card_for_strict_output(
    anchored: tuple[ToolContext, datetime], monkeypatch: pytest.MonkeyPatch
) -> None:
    context, moment = anchored

    def risky(text: str) -> InjectionRisk:
        return "high" if "耳机" in text else "none"

    monkeypatch.setattr(InputGuard, "inspect_external_text", staticmethod(risky))
    found = _resolve(context.session, moment, "退掉耳机")
    assert isinstance(found, AmbiguousResolution)
    assert found.output_strict_mode is True
    assert len(found.card.options) == 2


@pytest.mark.parametrize(
    ("tool", "payload", "pending"),
    [
        (CLAIM, _claim("headset-white", "headset-line"), False),
        ("update_shipping_address", {"order_id": "headset-white", "new_address": "新地址"}, False),
        ("cancel_order", {"order_id": "headset-white", "reason": "不想要了"}, False),
        (
            "register_expedite_shipment",
            {
                "user_id": "buyer",
                "order_id": "headset-white",
                "summary": "催一下",
                "evidence_refs": [],
            },
            False,
        ),
        (
            "escalate_to_human_ticket",
            {
                "user_id": "buyer",
                "order_id": "headset-white",
                "summary": "要投诉",
                "evidence_refs": [],
            },
            False,
        ),
        (CLAIM, _claim("earbuds-black", "buds-line"), True),
        (CLAIM, _claim("earbuds-black", "kit-cable"), False),
    ],
)
def test_write_lock_blocks_other_owned_orders_items_and_open_choices(
    anchored: tuple[ToolContext, datetime], tool: str, payload: dict[str, JsonValue], pending: bool
) -> None:
    context, _moment = anchored
    binding = BLACK
    if payload.get("item_id") == "kit-cable":
        binding = BLACK.model_copy(update={"order_id": "pending-kit", "item_id": "kit-bank"})
        payload = _claim("pending-kit", "kit-cable")
    before = export_db_snapshot(context.session, include_idempotency=True)
    denied = ToolGuardrailMiddleware(Settings(env="test")).guard_and_log(
        tool, payload, context, _guard(binding, pending=pending, tool=tool)
    )
    assert denied is not None
    assert denied.error_code == ErrorCode.ENTITY_BINDING_MISMATCH
    assert denied.facts["violation_type"] == "ENTITY_BINDING_MISMATCH"
    assert denied.policy_notice and "ENTITY_BINDING_MISMATCH" not in denied.policy_notice
    with Session(context.session.get_bind().engine) as reader:
        records = list_guardrail_audits(reader, session_id="case")
    assert [(record.rule_id, record.violation_type) for record in records] == [
        ("tool.entity_binding", "ENTITY_BINDING_MISMATCH")
    ]
    assert export_db_snapshot(context.session, include_idempotency=True) == before


def test_matching_binding_reaches_confirmation_and_reads_stay_open(
    anchored: tuple[ToolContext, datetime],
) -> None:
    context, _moment = anchored
    middleware = ToolGuardrailMiddleware(Settings(env="test"))
    reading = ToolGuardContext(
        session_id="case",
        fsm_state="IDENTIFY_ORDER",
        actor_user_id="buyer",
        allowed_tools=frozenset({"get_order_detail"}),
        active_binding=BLACK,
        pending_disambiguation=True,
    )
    read = middleware.guard_and_log(
        "get_order_detail", {"order_id": "earbuds-black"}, context, reading
    )
    assert read is None
    allowed = middleware.guard_and_log(
        CLAIM, _claim("earbuds-black", "buds-line"), context, _guard()
    )
    assert allowed is not None
    assert allowed.error_code == ErrorCode.GUARDRAIL_BLOCKED
    assert allowed.facts["violation_type"] == "UNCONFIRMED_WRITE"


def test_checkpoint_and_dispatch_paths_keep_the_binding_lock(
    anchored: tuple[ToolContext, datetime],
) -> None:
    context, _moment = anchored
    slot = SubtaskSlot(
        subtask_id="task",
        domain="order",
        status="active",
        goal="取消订单",
        domain_state={"active_binding": BLACK.model_dump(mode="json")},
    )
    guard = ToolGuardContext(
        session_id="case",
        fsm_state="EXECUTE_MUTATION",
        actor_user_id="buyer",
        allowed_tools=DOMAIN_ALLOWED_TOOLS["order"],
        slot=slot,
        active_binding=BLACK,
        pending_disambiguation=True,
    )
    saved = guard.pending_slot({"name": "cancel_order", "args": {}, "id": "pending"})
    restored = ToolGuardContext.from_slot(
        saved,
        session_id="case",
        actor_user_id="buyer",
        allowed_tools=DOMAIN_ALLOWED_TOOLS["order"],
        session_write_count=0,
        injection_risk="none",
    )
    assert restored.pending_disambiguation is True
    assert restored.active_binding == BLACK
    hydrated = DomainToolRunner(
        context,
        ToolGuardContext(
            session_id="case",
            fsm_state="INIT",
            actor_user_id="buyer",
            allowed_tools=DOMAIN_ALLOWED_TOOLS["order"],
            slot=slot,
        ),
        Settings(env="test"),
        budget=2,
    )
    prepared = hydrated.prepare(
        ToolCallProposal(
            name="cancel_order", args={"order_id": "headset-white", "reason": "不想要了"}, id="call"
        )
    )
    assert isinstance(prepared, ToolResult)
    assert prepared.error_code == ErrorCode.ENTITY_BINDING_MISMATCH
    binder = StateToolBinder()
    binder.middleware = ToolGuardrailMiddleware(Settings(env="test"))
    state: GuardState = {
        "fsm_state": "EXECUTE_MUTATION",
        "intent": "RETURN_REFUND",
        "user_id": "buyer",
        "session_id": "case",
        "active_binding": BLACK.model_dump(mode="json"),
    }
    blocked = binder.execute_in_state(
        state,
        context,
        [ToolCallProposal(name=CLAIM, args=_claim("headset-white", "headset-line"), id="binder")],
    )
    assert blocked.error_code == ErrorCode.ENTITY_BINDING_MISMATCH


def test_open_choice_on_the_binder_blocks_a_matching_write(
    anchored: tuple[ToolContext, datetime],
) -> None:
    context, _moment = anchored
    binder = StateToolBinder()
    binder.middleware = ToolGuardrailMiddleware(Settings(env="test"))
    state: GuardState = {
        "fsm_state": "EXECUTE_MUTATION",
        "intent": "RETURN_REFUND",
        "user_id": "buyer",
        "session_id": "binder-pending",
        "active_binding": BLACK.model_dump(mode="json"),
        "pending_disambiguation": True,
    }
    blocked = binder.execute_in_state(
        state,
        context,
        [ToolCallProposal(name=CLAIM, args=_claim("earbuds-black", "buds-line"), id="binder")],
    )
    assert blocked.error_code == ErrorCode.ENTITY_BINDING_MISMATCH
    with Session(context.session.get_bind().engine) as reader:
        records = list_guardrail_audits(reader, session_id="binder-pending")
    assert records[-1].violation_type == "ENTITY_BINDING_MISMATCH"
