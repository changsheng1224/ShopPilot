from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts import AgentDomain, ConfirmationSnapshot, EntityBinding, TaskFrame
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.db.models import Order
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path, reset_and_load_seed
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.pricing.refund import calculate_refund_quote
from shoppilot.state.task_stack import (
    TaskStack,
    close_frame,
    push_frame,
    resume_frame,
    switch_frame,
)

NOW = datetime(2026, 1, 15, 12, tzinfo=UTC)
SETTINGS = Settings(env="test", suspended_confirm_ttl_seconds=60)


@pytest.fixture
def shop(db_session: Session) -> Session:
    reset_and_load_seed(db_session, builtin_seed_path(BuiltinSeed.MULTI_ORDER), SETTINGS)
    return db_session


def frame(key: str, domain: AgentDomain = "sales") -> TaskFrame:
    return TaskFrame(frame_id=key, domain=domain, goal=key)


def push(stack: TaskStack, new: TaskFrame, *, co_active: bool = False, limit: int = 5) -> TaskStack:
    return push_frame(
        stack, new, now=NOW, turn_index=2, write_epoch=3, max_open_frames=limit, co_active=co_active
    )


def suspended(target: TaskFrame) -> TaskStack:
    return push(push(TaskStack(), target), frame("查物流", "order"))


def order_frame() -> TaskFrame:
    card = ConfirmationSnapshot(
        intent="CHANGE_ADDRESS", order_id="pending-kit", order_version=1, new_address="乙地"
    )
    return TaskFrame(
        frame_id="A",
        domain="order",
        goal="改址",
        binding=EntityBinding(order_id="pending-kit", order_version=1),
        domain_state={
            "order_card": {
                "session_id": "s",
                "actor_user_id": "buyer",
                "subtask_id": "A",
                "shown_turn": 1,
                "snapshot": card.model_dump(mode="json"),
            }
        },
    )


def case_frame(shop: Session) -> TaskFrame:
    quote = calculate_refund_quote(
        shop, order_id="earbuds-black", item_ids=("buds-line",), reason_code="DAMAGED", now=NOW
    )
    card = ConfirmationSnapshot(
        intent="RETURN_REFUND",
        order_id=quote.order_id,
        order_version=quote.order_version,
        item_id="buds-line",
        reason_code="DAMAGED",
        reason="破损",
        quote_hash=quote.quote_hash,
        refund_cents=quote.max_refundable_cents,
    )
    return TaskFrame(
        frame_id="A",
        domain="after_sales",
        goal="退货",
        binding=EntityBinding(
            order_id=quote.order_id, item_id="buds-line", order_version=quote.order_version
        ),
        domain_state={
            "fsm_state": "AWAITING_USER_CONFIRM",
            "refund_quote": quote.model_dump(mode="json"),
            "bound_order_id": quote.order_id,
            "bound_item_id": "buds-line",
            "bound_order_version": 1,
            "eligibility_result": {"decision": "allow"},
            "confirmation_snapshot": card.model_dump(mode="json"),
            "user_confirmed": False,
            "reason": "破损",
        },
    )


def test_nested_close_offers_last_suspended_and_keeps_co_active_open(shop: Session) -> None:
    stack = push(TaskStack(), order_frame())
    stack = push(stack, frame("选购"), co_active=True)
    stack = push(push(stack, frame("B", "dispute")), frame("C", "order"))
    assert stack.frame_stack == ("A", "B", "C") and stack.co_active_frame_ids == ("选购",)
    assert TaskStack.model_validate_json(stack.model_dump_json(), strict=True) == stack
    stopped = close_frame(stack, "C", status="completed")
    assert (
        stopped.stack.active_frame_id is None
        and stopped.resume_prompt
        and stopped.resume_prompt.frame_id == "B"
    )
    assert stopped.stack.frames["选购"].status == "active"
    back = resume_frame(
        stopped.stack,
        "A",
        session=shop,
        actor_user_id="buyer",
        turn_index=5,
        now=NOW,
        write_epoch=3,
        write_events=[],
        settings=SETTINGS,
    )
    assert (
        back.stack.frame_stack == ("B", "A")
        and back.stack.frames["A"].domain_state == order_frame().domain_state
    )
    ended = close_frame(back.stack, "选购", status="cancelled")
    assert ended.stack.active_frame_id == "A" and not ended.stack.co_active_frame_ids
    assert ended.resume_prompt is None


def test_open_limit_counts_co_active_and_closed_frames_release_capacity() -> None:
    stack = push(push(TaskStack(), frame("A", "order")), frame("S"), co_active=True)
    before = stack.model_dump_json()
    with pytest.raises(ShopPilotDomainError) as error:
        push(stack, frame("B", "order"), limit=2)
    assert error.value.error_code == ErrorCode.INVALID_STATE and stack.model_dump_json() == before
    closed = close_frame(stack, "S", status="completed")
    assert push(closed.stack, frame("B", "order"), limit=2).active_frame_id == "B"


def test_pending_write_cannot_be_displaced_by_push_or_switch(shop: Session) -> None:
    writer = frame("B", "order").model_copy(
        update={"domain_state": {"pending_proposal": {"id": "saved"}}}
    )
    stack = push(push(TaskStack(), order_frame()), writer)
    before = stack.model_dump_json()
    with pytest.raises(ShopPilotDomainError) as pushed:
        push(stack, frame("C"))
    with pytest.raises(ShopPilotDomainError) as switched:
        switch_frame(
            stack,
            "A",
            session=shop,
            actor_user_id="buyer",
            turn_index=3,
            now=NOW,
            write_epoch=3,
            write_events=[],
            settings=SETTINGS,
        )
    assert pushed.value.error_code == switched.value.error_code == ErrorCode.INVALID_STATE
    assert stack.model_dump_json() == before


@pytest.mark.parametrize(
    ("elapsed", "writes", "required"),
    [
        (60, (), False),
        (61, (), True),
        (10, ("same",), False),
        (10, ("other", "same"), True),
    ],
)
@pytest.mark.parametrize("domain", ["order", "after_sales"])
def test_switch_keeps_valid_card_and_latches_redisplay_past_ttl_or_any_other_write(
    shop: Session,
    domain: str,
    elapsed: int,
    writes: tuple[str, ...],
    required: bool,
) -> None:
    original = order_frame() if domain == "order" else case_frame(shop)
    oid = original.binding.order_id
    assert oid
    events = [
        (3, "old"),
        *((i, oid if name == "same" else "transit-bank") for i, name in enumerate(writes, 4)),
    ]
    stack = suspended(original)
    before = export_db_snapshot(shop, include_idempotency=True)
    result = switch_frame(
        stack,
        "A",
        session=shop,
        actor_user_id="buyer",
        turn_index=4,
        now=NOW + timedelta(seconds=elapsed),
        write_epoch=3 + len(writes),
        write_events=events,
        settings=SETTINGS,
    )
    restored = TaskStack.model_validate_json(result.stack.model_dump_json(), strict=True)
    target = restored.frames["A"]
    assert restored.active_frame_id == "A" and target.reconfirm_required is required
    assert target.domain_state == original.domain_state
    assert target.suspended_at is None and stack.frames["A"].suspended_at == NOW
    previous = restored.frames["查物流"]
    assert previous.status == "suspended" and previous.write_epoch_at_suspend == events[-1][0]
    assert before == export_db_snapshot(shop, include_idempotency=True)


def test_resume_foreign_or_missing_order_leaves_original_stack_active(shop: Session) -> None:
    for order_id in ("member-order", "removed-order"):
        target = frame("A", "order").model_copy(
            update={"binding": EntityBinding(order_id=order_id, order_version=1)}
        )
        stack = suspended(target)
        before = stack.model_dump_json()
        with pytest.raises(ShopPilotDomainError) as error:
            resume_frame(
                stack,
                "A",
                session=shop,
                actor_user_id="buyer",
                turn_index=3,
                now=NOW,
                write_epoch=3,
                write_events=[],
                settings=SETTINGS,
            )
        assert error.value.error_code == ErrorCode.NOT_FOUND and stack.model_dump_json() == before


@pytest.mark.parametrize("shipped", [True, False])
def test_resume_invalidates_order_card_on_shipment_or_changed_version(
    shop: Session, shipped: bool
) -> None:
    stack = suspended(order_frame())
    order = shop.get(Order, "pending-kit")
    assert order
    order.version += 1
    if shipped:
        order.status, order.shipped_at = "SHIPPED", NOW
    shop.commit()
    result = resume_frame(
        stack,
        "A",
        session=shop,
        actor_user_id="buyer",
        turn_index=4,
        now=NOW + timedelta(seconds=61),
        write_epoch=3,
        write_events=[],
        settings=SETTINGS,
    )
    target = result.stack.frames["A"]
    assert target.binding.order_version == 2 and not target.domain_state.get("order_card")
    assert result.invalidated_reason == (
        "order_not_editable" if shipped else "order_version_changed"
    )
    assert not target.reconfirm_required and order.shipping_address == "演练地址甲"


@pytest.mark.parametrize("changed_version", [True, False])
def test_resume_rechecks_case_before_redisplay_on_version_change_or_quote_expiry(
    shop: Session, changed_version: bool
) -> None:
    original = case_frame(shop)
    stack = suspended(original)
    order = shop.get(Order, original.binding.order_id)
    assert order
    if changed_version:
        order.version += 1
        shop.commit()
    result = resume_frame(
        stack,
        "A",
        session=shop,
        actor_user_id="buyer",
        turn_index=4,
        now=NOW + timedelta(days=1),
        write_epoch=4,
        write_events=[(4, "other")],
        settings=SETTINGS,
    )
    target = result.stack.frames["A"]
    state = target.domain_state
    assert result.recheck_reason == (
        "order_version_changed" if changed_version else "refund_quote_expired"
    )
    assert state["fsm_state"] == "CHECK_ELIGIBILITY" and not target.reconfirm_required
    assert state["bound_order_version"] == target.binding.order_version == order.version
    assert state["reason"] == "破损" and state["user_confirmed"] is False
    assert not any(
        state.get(key) for key in ("confirmation_snapshot", "refund_quote", "eligibility_result")
    )


def test_early_after_sales_resume_only_refreshes_the_order_version(shop: Session) -> None:
    original = TaskFrame(
        frame_id="A",
        domain="after_sales",
        goal="售后",
        binding=EntityBinding(order_id="earbuds-black", item_id="buds-line", order_version=1),
        domain_state={
            "fsm_state": "INIT",
            "user_id": "buyer",
            "session_id": "s",
            "specialist_subtask_id": "A",
            "order_hint": "earbuds-black",
            "item_hint": "buds-line",
        },
    )
    order = shop.get(Order, "earbuds-black")
    assert order is not None
    order.version = 2
    shop.commit()
    result = resume_frame(
        suspended(original),
        "A",
        session=shop,
        actor_user_id="buyer",
        turn_index=4,
        now=NOW + timedelta(minutes=2),
        write_epoch=3,
        write_events=[],
        settings=SETTINGS,
    )
    target = result.stack.frames["A"]
    assert target.domain_state["fsm_state"] == "INIT"
    assert target.binding.order_version == 2
    assert "confirmation_snapshot" not in target.domain_state


def test_modifying_resumed_card_does_not_rewrite_suspended_snapshot(shop: Session) -> None:
    original = suspended(order_frame())
    checkpoint = original.model_dump_json()
    resumed = resume_frame(
        original,
        "A",
        session=shop,
        actor_user_id="buyer",
        turn_index=4,
        now=NOW + timedelta(minutes=2),
        write_epoch=3,
        write_events=[],
        settings=SETTINGS,
    )
    current = resumed.stack.frames["A"]
    card = current.domain_state["order_card"]
    assert isinstance(card, dict) and current.reconfirm_required
    card["shown_turn"] = 4
    assert original.model_dump_json() == checkpoint


def test_suspending_again_before_redisplay_preserves_required_confirmation(shop: Session) -> None:
    first = resume_frame(
        suspended(order_frame()),
        "A",
        session=shop,
        actor_user_id="buyer",
        turn_index=4,
        now=NOW + timedelta(minutes=2),
        write_epoch=3,
        write_events=[],
        settings=SETTINGS,
    )
    assert first.stack.frames["A"].reconfirm_required
    later = NOW + timedelta(minutes=3)
    interrupted = push_frame(
        first.stack, frame("再次插话"), now=later, turn_index=5, write_epoch=3, max_open_frames=5
    )
    restored = resume_frame(
        interrupted,
        "A",
        session=shop,
        actor_user_id="buyer",
        turn_index=6,
        now=later,
        write_epoch=3,
        write_events=[],
        settings=SETTINGS,
    )
    assert restored.stack.frames["A"].reconfirm_required
