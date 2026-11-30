from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.dto import AfterSalesStatus, AfterSalesType
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.db.models import (
    AfterSales,
    DisputeTicket,
    IdempotencyRecord,
    Order,
    OrderItem,
    Product,
    Sku,
    User,
)
from shoppilot.db.session import SessionLocal, create_db_engine
from shoppilot.services.idempotency import canonical_request_hash, execute_idempotent
from shoppilot.services.locking import update_with_optimistic_lock
from shoppilot.services.mutations import (
    advance_after_sales_status,
    cancel_order,
    create_after_sales_request,
    create_dispute_ticket,
    update_shipping_address,
)


@pytest.fixture
def commerce(db_session: Session) -> Session:
    db_session.add_all(
        [
            User(user_id="buyer", name="Buyer", vip_level="regular"),
            User(user_id="other", name="Other", vip_level="regular"),
            Product(
                product_id="p",
                shop_id="shop",
                name="Item",
                category="audio",
                return_policy_tag="returnable",
            ),
        ]
    )
    db_session.flush()
    db_session.add(
        Sku(
            sku_id="s",
            product_id="p",
            price_cents=500,
            specs={},
            available_stock=4,
            frozen_stock=1,
            dispatch_within_hours=24,
        )
    )
    for key, state in [("paid", "PAID"), ("shipped", "SHIPPED"), ("created", "CREATED")]:
        db_session.add(
            Order(
                order_id=key,
                user_id="buyer",
                shop_id="shop",
                status=state,
                paid_cents=500,
                shipping_cents=0,
                shipping_address="before",
            )
        )
    db_session.flush()
    for key in ("paid", "shipped", "created"):
        db_session.add(
            OrderItem(
                item_id="item-" + key,
                order_id=key,
                sku_id="s",
                qty=2,
                unit_price_cents=250,
                paid_cents=500,
            )
        )
    db_session.commit()
    return db_session


def apply(
    session: Session,
    *,
    key: str = "apply",
    amount: int = 200,
    version: int = 1,
    kind: AfterSalesType = "REFUND_ONLY",
    item: str = "item-shipped",
) -> MutationResult:
    return create_after_sales_request(
        session,
        idempotency_key=key,
        order_id="shipped",
        item_id=item,
        expected_order_version=version,
        after_sales_type=kind,
        refund_cents=amount,
        reason="damage",
    )


def advance(
    session: Session, receipt: MutationResult, state: AfterSalesStatus, tracking: str | None = None
) -> MutationResult:
    assert receipt.new_version is not None
    return advance_after_sales_status(
        session,
        idempotency_key=f"{receipt.entity_id}:{state}",
        after_sales_id=receipt.entity_id,
        expected_version=receipt.new_version,
        target_status=state,
        return_tracking_no=tracking,
    )


def test_hash_is_canonical_for_reordered_json_keys() -> None:
    assert canonical_request_hash(
        {"x": {"b": 1, "a": "退"}, "y": [1, 2]}
    ) == canonical_request_hash({"y": [1, 2], "x": {"a": "退", "b": 1}})
    assert canonical_request_hash({"y": [1, 2]}) != canonical_request_hash({"y": [2, 1]})


def test_application_replay_payload_conflict_and_failed_key_reuse(commerce: Session) -> None:
    with pytest.raises(ShopPilotDomainError) as stale:
        apply(commerce, version=2)
    assert stale.value.error_code is ErrorCode.VERSION_CONFLICT
    assert commerce.scalar(select(func.count()).select_from(IdempotencyRecord)) == 0
    result = apply(commerce)
    assert result.detail == "damage" and result.new_version == 1
    assert apply(commerce) == result.model_copy(update={"replayed": True})
    with pytest.raises(ShopPilotDomainError) as conflict:
        apply(commerce, amount=201)
    assert conflict.value.error_code is ErrorCode.IDEMPOTENCY_CONFLICT
    assert commerce.scalars(select(AfterSales.after_sales_id)).all() == [result.entity_id]
    assert commerce.scalar(select(Order.version).where(Order.order_id == "shipped")) == 2


def test_action_error_rolls_back_partial_writes_and_receipt(commerce: Session) -> None:
    def broken_action() -> MutationResult:
        commerce.execute(update(Sku).values(available_stock=0))
        raise RuntimeError("simulated failure")

    with pytest.raises(RuntimeError, match="simulated"):
        execute_idempotent(
            commerce, idempotency_key="retry", operation="cancel", payload={}, action=broken_action
        )
    assert commerce.scalar(select(Sku.available_stock)) == 4
    assert commerce.scalar(select(func.count()).select_from(IdempotencyRecord)) == 0


def change_address(session: Session, key: str, address: str, version: int = 1) -> MutationResult:
    return update_shipping_address(
        session, idempotency_key=key, order_id="paid", expected_version=version, new_address=address
    )


def test_two_live_sessions_reject_stale_snapshot_and_allow_fresh_retry(commerce: Session) -> None:
    with SessionLocal(bind=commerce.get_bind()) as second:
        original = select(Order.version).where(Order.order_id == "paid")
        assert commerce.scalar(original) == second.scalar(original) == 1
        assert change_address(commerce, "first", "A").new_version == 2
        with pytest.raises(ShopPilotDomainError) as stale:
            change_address(second, "second", "B")
        assert stale.value.error_code is ErrorCode.VERSION_CONFLICT
        assert second.scalar(select(Order.shipping_address).where(Order.order_id == "paid")) == "A"
        assert change_address(second, "second", "B", 2).new_version == 3


@pytest.mark.parametrize("same_key", [True, False])
def test_overlapping_writers_apply_one_change(
    commerce: Session, tmp_db_url: str, same_key: bool
) -> None:
    gate = Barrier(2)
    engine = create_db_engine(tmp_db_url)

    def worker(index: int) -> MutationResult | ErrorCode:
        with SessionLocal(bind=engine) as session:
            assert session.scalar(select(Order.version).where(Order.order_id == "paid")) == 1
            gate.wait(timeout=10)
            try:
                return change_address(session, "both" if same_key else str(index), "A")
            except ShopPilotDomainError as error:
                return error.error_code

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(worker, range(2)))
    finally:
        engine.dispose()
    writes = [r for r in results if isinstance(r, MutationResult)]
    assert sum(not r.replayed for r in writes) == 1
    if same_key:
        assert sum(r.replayed for r in writes) == 1
    else:
        assert ErrorCode.VERSION_CONFLICT in results
    assert commerce.scalar(select(Order.version).where(Order.order_id == "paid")) == 2
    assert commerce.scalar(select(func.count()).select_from(IdempotencyRecord)) == 1


@pytest.mark.parametrize(("oid", "stock"), [("paid", 6), ("created", 4)])
def test_cancel_restores_only_deducted_inventory_once(
    commerce: Session, oid: str, stock: int
) -> None:
    def cancel() -> MutationResult:
        return cancel_order(
            commerce, idempotency_key="cancel", order_id=oid, expected_version=1, reason="duplicate"
        )

    assert cancel().detail == "duplicate"
    assert cancel().replayed
    assert commerce.scalar(select(Order.status).where(Order.order_id == oid)) == "CANCELLED"
    assert commerce.execute(select(Sku.available_stock, Sku.frozen_stock)).one() == (stock, 1)


def test_shipped_order_prohibits_address_change_and_cancellation(commerce: Session) -> None:
    with pytest.raises(ShopPilotDomainError) as address:
        update_shipping_address(
            commerce, idempotency_key="a", order_id="shipped", expected_version=1, new_address="new"
        )
    with pytest.raises(ShopPilotDomainError) as cancel:
        cancel_order(
            commerce, idempotency_key="c", order_id="shipped", expected_version=1, reason="late"
        )
    assert address.value.error_code is cancel.value.error_code is ErrorCode.INVALID_STATE
    assert commerce.scalar(select(func.count()).select_from(IdempotencyRecord)) == 0


def test_missing_entity_and_cross_order_item_leave_no_side_effects(commerce: Session) -> None:
    with pytest.raises(ShopPilotDomainError) as missing:
        cancel_order(
            commerce, idempotency_key="x", order_id="absent", expected_version=1, reason="missing"
        )
    assert missing.value.error_code is ErrorCode.NOT_FOUND
    with pytest.raises(ShopPilotDomainError):
        apply(commerce, item="item-paid")
    assert commerce.scalar(select(Order.version).where(Order.order_id == "shipped")) == 1
    assert commerce.scalar(select(func.count()).select_from(AfterSales)) == 0


@pytest.mark.parametrize("amount", [True, -1, 100.5, "100"])
def test_amount_requires_nonnegative_integer_cents(commerce: Session, amount: object) -> None:
    with pytest.raises(ShopPilotDomainError) as invalid:
        # Deliberately exercise the runtime service boundary with invalid client input.
        apply(commerce, amount=amount)  # type: ignore[arg-type]
    assert invalid.value.error_code is ErrorCode.VALIDATION_ERROR
    assert commerce.scalar(select(func.count()).select_from(IdempotencyRecord)) == 0


@pytest.mark.parametrize("kind", ["RETURN_REFUND", "EXCHANGE"])
def test_return_requires_tracking_and_receipt_before_completion(
    commerce: Session, kind: AfterSalesType
) -> None:
    request = apply(commerce, kind=kind, amount=200 if kind == "RETURN_REFUND" else 0)
    approved = advance(commerce, request, "APPROVED")
    with pytest.raises(ShopPilotDomainError) as skip:
        advance(commerce, approved, "REFUNDED")
    assert skip.value.error_code is ErrorCode.INVALID_STATE
    with pytest.raises(ShopPilotDomainError):
        advance(commerce, approved, "RETURNING")
    returning = advance(commerce, approved, "RETURNING", "tracking")
    received = advance(commerce, returning, "RECEIVED")
    target: AfterSalesStatus = "REFUNDED" if kind == "RETURN_REFUND" else "CLOSED"
    completed = advance(commerce, received, target)
    replay = advance(commerce, received, target)
    assert replay == completed.model_copy(update={"replayed": True})
    row = commerce.get(AfterSales, request.entity_id)
    assert row and row.status == target and row.return_tracking_no == "tracking"
    assert bool(row.refund_id) == (kind == "RETURN_REFUND")
    assert commerce.scalar(
        select(OrderItem.refunded_cents).where(OrderItem.item_id == "item-shipped")
    ) == (200 if kind == "RETURN_REFUND" else 0)


def test_refund_cap_blocks_inflight_overcommit_and_rechecks_at_settlement(
    commerce: Session,
) -> None:
    first = apply(commerce, amount=300)
    with pytest.raises(ShopPilotDomainError) as overcommit:
        apply(commerce, key="second", amount=250, version=2)
    assert overcommit.value.error_code is ErrorCode.INVALID_STATE
    first_approved = advance(commerce, first, "APPROVED")
    advance(commerce, first_approved, "REFUNDED")
    # Defense-in-depth: even if an approved record exceeds remaining balance, settlement rolls back.
    commerce.add(
        AfterSales(
            after_sales_id="seeded-excess",
            order_id="shipped",
            item_id="item-shipped",
            after_sales_type="REFUND_ONLY",
            refund_cents=250,
            status="APPROVED",
            version=2,
        )
    )
    commerce.commit()
    with pytest.raises(ShopPilotDomainError) as cap:
        advance_after_sales_status(
            commerce,
            idempotency_key="settle-excess",
            after_sales_id="seeded-excess",
            expected_version=2,
            target_status="REFUNDED",
        )
    assert cap.value.error_code is ErrorCode.INVALID_STATE
    row = commerce.get(AfterSales, "seeded-excess")
    assert row and (row.status, row.version, row.refund_id) == ("APPROVED", 2, None)
    assert (
        commerce.scalar(select(OrderItem.refunded_cents).where(OrderItem.item_id == "item-shipped"))
        == 300
    )


def test_unshipped_order_blocks_return_exchange_and_post_refund_cancel(commerce: Session) -> None:
    kinds: tuple[AfterSalesType, ...] = ("RETURN_REFUND", "EXCHANGE")
    for kind in kinds:
        with pytest.raises(ShopPilotDomainError) as err:
            create_after_sales_request(
                commerce,
                idempotency_key=f"paid-{kind}",
                order_id="paid",
                item_id="item-paid",
                expected_order_version=1,
                after_sales_type=kind,
                refund_cents=0 if kind == "EXCHANGE" else 100,
                reason="early",
            )
        assert err.value.error_code is ErrorCode.INVALID_STATE
    refund_req = create_after_sales_request(
        commerce,
        idempotency_key="paid-refund-only",
        order_id="paid",
        item_id="item-paid",
        expected_order_version=1,
        after_sales_type="REFUND_ONLY",
        refund_cents=100,
        reason="partial",
        reason_code="NO_REASON",
    )
    saved = commerce.get(AfterSales, refund_req.entity_id)
    assert saved is not None and (saved.reason_code, saved.reason) == ("NO_REASON", "partial")
    with pytest.raises(ShopPilotDomainError) as blocked:
        cancel_order(
            commerce,
            idempotency_key="cancel-after-as",
            order_id="paid",
            expected_version=2,
            reason="try cancel",
        )
    assert blocked.value.error_code is ErrorCode.INVALID_STATE
    settled = advance(commerce, advance(commerce, refund_req, "APPROVED"), "REFUNDED")
    advance(commerce, settled, "CLOSED")
    with pytest.raises(ShopPilotDomainError) as already_refunded:
        cancel_order(
            commerce,
            idempotency_key="cancel-closed",
            order_id="paid",
            expected_version=2,
            reason="late cancellation",
        )
    assert already_refunded.value.error_code is ErrorCode.INVALID_STATE
    assert commerce.scalar(select(Order.status).where(Order.order_id == "paid")) == "PAID"
    assert commerce.scalar(select(Sku.available_stock)) == 4


@pytest.mark.parametrize("kind", ["REFUND_ONLY", "RETURN_REFUND"])
def test_shipping_cannot_replace_positive_item_refund(
    commerce: Session, kind: AfterSalesType
) -> None:
    commerce.execute(update(Order).where(Order.order_id == "shipped").values(shipping_cents=50))
    commerce.commit()
    with pytest.raises(ShopPilotDomainError) as invalid:
        create_after_sales_request(
            commerce,
            idempotency_key="shipping-only",
            order_id="shipped",
            item_id="item-shipped",
            expected_order_version=1,
            after_sales_type=kind,
            refund_cents=0,
            shipping_refund_cents=50,
            reason="damage",
        )
    assert invalid.value.error_code is ErrorCode.VALIDATION_ERROR
    assert commerce.scalar(select(Order.version).where(Order.order_id == "shipped")) == 1


def test_closed_case_releases_only_unsettled_shipping(commerce: Session) -> None:
    commerce.execute(
        update(Order).where(Order.order_id == "paid").values(shipping_cents=50, paid_cents=550)
    )
    commerce.commit()

    def request(key: str, version: int) -> MutationResult:
        return create_after_sales_request(
            commerce,
            idempotency_key=key,
            order_id="paid",
            item_id="item-paid",
            expected_order_version=version,
            after_sales_type="REFUND_ONLY",
            refund_cents=500,
            shipping_refund_cents=50,
            reason="damage",
        )

    advance(commerce, request("withdraw", 1), "CLOSED")
    refunded = advance(commerce, advance(commerce, request("settle", 2), "APPROVED"), "REFUNDED")
    advance(commerce, refunded, "CLOSED")
    with pytest.raises(ShopPilotDomainError) as duplicate:
        request("repeat-shipping", 3)
    assert duplicate.value.error_code is ErrorCode.INVALID_STATE
    assert commerce.scalar(select(Order.version).where(Order.order_id == "paid")) == 3


def test_after_sales_type_amount_rules_and_recovery_transitions(commerce: Session) -> None:
    with pytest.raises(ShopPilotDomainError) as zero_refund:
        apply(commerce, key="zero", amount=0, kind="REFUND_ONLY")
    assert zero_refund.value.error_code is ErrorCode.VALIDATION_ERROR
    with pytest.raises(ShopPilotDomainError) as cash_exchange:
        apply(commerce, key="cash-ex", amount=10, kind="EXCHANGE")
    assert cash_exchange.value.error_code is ErrorCode.VALIDATION_ERROR
    approved_ret = advance(commerce, apply(commerce, key="ret1", kind="RETURN_REFUND"), "APPROVED")
    # Overlapping return on same item is rejected while an active return exists.
    with pytest.raises(ShopPilotDomainError) as overlap:
        apply(commerce, key="ret2", kind="REFUND_ONLY", amount=10, version=2)
    assert overlap.value.error_code is ErrorCode.INVALID_STATE
    # Approved return can be closed if buyer withdraws.
    closed = advance(commerce, approved_ret, "CLOSED")
    assert closed.new_version == 3
    # Warehouse can reject an inspected return at RECEIVED.
    second = apply(commerce, key="ret3", kind="RETURN_REFUND", amount=100, version=2)
    receiving = advance(commerce, advance(commerce, second, "APPROVED"), "RETURNING", "trk-2")
    received = advance(commerce, receiving, "RECEIVED")
    rejected = advance(commerce, received, "REJECTED")
    assert rejected.new_version == 5


def test_ticket_checks_ownership_and_leaves_order_version_untouched(commerce: Session) -> None:
    def ticket(user_id: str) -> MutationResult:
        return create_dispute_ticket(
            commerce,
            idempotency_key="key",
            user_id=user_id,
            order_id="paid",
            category="damage",
            summary="cracked",
            evidence_refs=["image"],
        )

    with pytest.raises(ShopPilotDomainError):
        ticket("other")
    result = ticket("buyer")
    assert ticket("buyer").entity_id == result.entity_id
    assert commerce.scalar(select(func.count()).select_from(DisputeTicket)) == 1
    assert commerce.scalar(select(Order.version).where(Order.order_id == "paid")) == 1
    # The same key belongs to an independent namespace for another operation.
    assert change_address(commerce, "key", "new").new_version == 2


@pytest.mark.parametrize(
    ("oid", "version", "code"),
    [("paid", 7, ErrorCode.VERSION_CONFLICT), ("missing", 1, ErrorCode.NOT_FOUND)],
)
def test_conditional_update_distinguishes_missing_and_stale(
    commerce: Session,
    oid: str,
    version: int,
    code: ErrorCode,
) -> None:
    with pytest.raises(ShopPilotDomainError) as error:
        update_with_optimistic_lock(commerce, Order, oid, version, {"shipping_address": "changed"})
    assert error.value.error_code is code
    assert (
        commerce.scalar(select(Order.shipping_address).where(Order.order_id == "paid")) == "before"
    )


def test_replay_does_not_publish_unrelated_pending_changes(commerce: Session) -> None:
    result = change_address(commerce, "once", "new")
    other = commerce.get(Order, "created")
    assert other is not None
    other.shipping_address = "pending"
    assert change_address(commerce, "once", "new") == result.model_copy(update={"replayed": True})
    assert other in commerce.dirty
    with SessionLocal(bind=commerce.get_bind()) as observer:
        assert (
            observer.scalar(select(Order.shipping_address).where(Order.order_id == "created"))
            == "before"
        )
    commerce.rollback()


def test_different_items_compete_for_one_order_balance(commerce: Session) -> None:
    commerce.execute(
        update(OrderItem).where(OrderItem.item_id == "item-shipped").values(paid_cents=250)
    )
    commerce.add(
        OrderItem(
            order_id="shipped",
            item_id="second",
            sku_id="s",
            qty=2,
            unit_price_cents=250,
            paid_cents=250,
        )
    )
    commerce.commit()
    start = Barrier(2)
    engine = commerce.get_bind()

    def reserve(item_id: str) -> tuple[str, ErrorCode | None]:
        with SessionLocal(bind=engine) as worker:
            start.wait(timeout=10)
            try:
                apply(worker, item=item_id, key=item_id, amount=251)
            except ShopPilotDomainError as exc:
                return item_id, exc.error_code
            return item_id, None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(pool.map(reserve, ("item-shipped", "second")))
    assert list(results.values()).count(None) == 1
    (loser,) = (key for key, error in results.items() if error == ErrorCode.VERSION_CONFLICT)
    with pytest.raises(ShopPilotDomainError) as over:
        apply(commerce, item=loser, key=loser, amount=250, version=2)
    assert over.value.error_code == ErrorCode.INVALID_STATE
    remaining = apply(commerce, item=loser, key=loser, amount=249, version=2)
    approved = advance(commerce, remaining, "APPROVED")
    # Simulate an excessive stored approval on a different line: each line still fits.
    commerce.execute(
        update(AfterSales)
        .where(AfterSales.after_sales_id == approved.entity_id)
        .values(refund_cents=250)
    )
    commerce.commit()
    with pytest.raises(ShopPilotDomainError) as settlement:
        advance(commerce, approved, "REFUNDED")
    assert settlement.value.error_code == ErrorCode.INVALID_STATE
    saved = commerce.get(AfterSales, approved.entity_id)
    assert saved and (saved.status, saved.refund_id) == ("APPROVED", None)
    assert commerce.scalar(select(func.sum(OrderItem.refunded_cents))) == 0
    commerce.execute(
        update(AfterSales)
        .where(AfterSales.after_sales_id == approved.entity_id)
        .values(refund_cents=249)
    )
    commerce.commit()
    receipt = advance(commerce, approved, "REFUNDED")
    replay = advance(commerce, approved, "REFUNDED")
    assert replay.replayed and replay.entity_id == receipt.entity_id
    assert commerce.scalar(select(func.sum(OrderItem.refunded_cents))) == 249


def test_rejected_and_closed_cases_cannot_issue_refunds(commerce: Session) -> None:
    rejected = advance(commerce, apply(commerce), "REJECTED")
    closed = advance(commerce, rejected, "CLOSED")
    with pytest.raises(ShopPilotDomainError) as err:
        advance(commerce, closed, "REFUNDED")
    assert err.value.error_code is ErrorCode.INVALID_STATE
    assert (
        commerce.scalar(select(OrderItem.refunded_cents).where(OrderItem.item_id == "item-shipped"))
        == 0
    )
