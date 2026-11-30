from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.orm import Session

from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.db.models import (
    AfterSales,
    Coupon,
    DisputeTicket,
    Order,
    OrderItem,
    Product,
    Shipment,
    Sku,
    User,
    UserCoupon,
)
from shoppilot.services.queries_catalog import (
    get_product,
    get_sku_detail,
    list_user_coupons,
    search_products,
)
from shoppilot.services.queries_orders import (
    get_order_detail,
    get_shipment_tracking,
    get_user,
    list_order_after_sales,
    list_user_after_sales,
    list_user_disputes,
    list_user_orders,
)

NOW = datetime(2026, 11, 30, 12, tzinfo=UTC)


@pytest.fixture
def catalog(db_session: Session) -> Session:
    for product_id, name, shop, category in [
        ("a", "Studio 100%_Audio", "store", "audio"),
        ("b", "Studio Basic", "store", "audio"),
        ("c", "Studio Extra", "other", "audio"),
        ("d", "Studio Bag", "store", "bags"),
    ]:
        db_session.add(
            Product(
                product_id=product_id,
                name=name,
                shop_id=shop,
                category=category,
                return_policy_tag="returnable",
            )
        )
    db_session.flush()
    for sku_id, product_id, price, stock in [
        ("black", "a", 100, 0),
        ("blue", "a", 120, 3),
        ("green", "a", 450, 0),
        ("cheap", "b", 50, 1),
        ("expensive", "b", 300, 2),
        ("other-shop", "c", 100, 4),
        ("bag", "d", 100, 5),
    ]:
        db_session.add(
            Sku(
                sku_id=sku_id,
                product_id=product_id,
                price_cents=price,
                available_stock=stock,
                frozen_stock=2,
                specs={"color": sku_id},
                dispatch_within_hours=24,
            )
        )
    db_session.commit()
    return db_session


def test_price_bounds_apply_to_one_sku_and_return_all_variants(catalog: Session) -> None:
    products = search_products(
        catalog,
        query="STUDIO",
        category="audio",
        shop_id="store",
        min_price_cents=100,
        max_price_cents=120,
    )
    assert [p.product_id for p in products] == ["a"]
    assert [(s.sku_id, s.price_cents, s.available_stock) for s in products[0].skus] == [
        ("black", 100, 0),
        ("blue", 120, 3),
        ("green", 450, 0),
    ]
    assert [p.product_id for p in search_products(catalog, query="%_")] == ["a"]
    assert [p.product_id for p in search_products(catalog, limit=2)] == ["a", "b"]
    assert search_products(catalog, limit=0) == ()
    assert search_products(catalog, query="absent") == ()


def test_sku_detail_only_suggests_available_siblings(catalog: Session) -> None:
    detail = get_sku_detail(catalog, "black")
    assert detail is not None
    assert (detail.price_cents, detail.available_stock, detail.frozen_stock) == (100, 0, 2)
    assert (detail.shop_id, detail.product_name, detail.category, detail.return_policy_tag) == (
        "store",
        "Studio 100%_Audio",
        "audio",
        "returnable",
    )
    assert [(s.sku_id, s.specs) for s in detail.alternatives] == [("blue", {"color": "blue"})]
    assert detail.alternatives[0].dispatch_within_hours == 24
    available = get_sku_detail(catalog, "blue")
    assert available is not None and available.alternatives == ()
    assert get_sku_detail(catalog, "absent") is None
    product = get_product(catalog, "a")
    assert product is not None and [s.sku_id for s in product.skus] == ["black", "blue", "green"]
    assert get_product(catalog, "absent") is None


def test_queries_read_stored_stock_without_flushing_or_overwriting_pending_changes(
    catalog: Session,
) -> None:
    cached = catalog.get(Sku, "blue")
    assert cached is not None
    cached.available_stock = 99
    detail = get_sku_detail(catalog, "blue")
    assert detail is not None and detail.available_stock == 3
    assert cached.available_stock == 99 and cached in catalog.dirty
    catalog.rollback()


def test_price_and_limit_validation(catalog: Session) -> None:
    with pytest.raises(ShopPilotDomainError) as invalid:
        search_products(catalog, min_price_cents=1, max_price_cents=0)
    assert invalid.value.error_code is ErrorCode.VALIDATION_ERROR
    with pytest.raises(ShopPilotDomainError) as negative:
        search_products(catalog, limit=-1)
    assert negative.value.error_code is ErrorCode.VALIDATION_ERROR


def test_owned_coupon_instances_observe_validity_and_redemption(db_session: Session) -> None:
    db_session.add_all(
        User(user_id=u, name=u, vip_level="regular") for u in ("buyer", "other", "new")
    )
    day = timedelta(days=1)
    for coupon_id, start, end in [
        ("active", NOW, NOW + day),
        ("ended", NOW - day, NOW),
        ("future", NOW + day, NOW + 2 * day),
    ]:
        db_session.add(
            Coupon(
                coupon_id=coupon_id,
                coupon_type="shop",
                shop_id="store",
                min_spend_cents=100,
                pay_rate_bps=9000,
                valid_from=start,
                valid_until=end,
            )
        )
    db_session.flush()
    for key, user, coupon, used in [
        ("a", "buyer", "active", False),
        ("b", "buyer", "active", True),
        ("c", "buyer", "ended", False),
        ("d", "buyer", "future", False),
        ("e", "other", "active", False),
    ]:
        db_session.add(
            UserCoupon(user_coupon_id=key, user_id=user, coupon_id=coupon, is_redeemed=used)
        )
    db_session.commit()
    active = list_user_coupons(db_session, "buyer", now=NOW)
    assert active is not None
    assert [(c.user_coupon_id, c.shop_id, c.pay_rate_bps) for c in active] == [("a", "store", 9000)]
    all_owned = list_user_coupons(db_session, "buyer", only_available=False, now=NOW)
    assert all_owned is not None
    assert [(c.user_coupon_id, c.is_redeemed) for c in all_owned] == [
        ("a", False),
        ("b", True),
        ("c", False),
        ("d", False),
    ]
    assert list_user_coupons(db_session, "new", now=NOW) == ()
    assert list_user_coupons(db_session, "absent", now=NOW) is None


@pytest.fixture
def orders(catalog: Session) -> Session:
    catalog.add_all(User(user_id=u, name=u, vip_level="regular") for u in ("buyer", "other", "new"))
    catalog.flush()
    for oid, uid, age, status in [
        ("first", "buyer", 3, "PAID"),
        ("latest", "buyer", 1, "DELIVERED"),
        ("foreign", "other", 0, "PAID"),
    ]:
        catalog.add(
            Order(
                order_id=oid,
                user_id=uid,
                shop_id="store",
                status=status,
                shipping_address="address",
                paid_cents=300,
                shipping_cents=10,
                created_at=NOW - timedelta(days=age),
                version=3,
                delivered_at=NOW if status == "DELIVERED" else None,
            )
        )
    catalog.flush()
    for key, oid, sku in [
        ("i1", "latest", "black"),
        ("i2", "latest", "blue"),
        ("i3", "foreign", "other-shop"),
    ]:
        catalog.add(
            OrderItem(
                item_id=key,
                order_id=oid,
                sku_id=sku,
                qty=1,
                unit_price_cents=120,
                paid_cents=110,
                refunded_cents=10,
            )
        )
    catalog.flush()
    for oid, uid, item in [("latest", "buyer", "i1"), ("foreign", "other", "i3")]:
        catalog.add_all(
            [
                AfterSales(
                    after_sales_id="as-" + oid,
                    order_id=oid,
                    item_id=item,
                    after_sales_type="REFUND_ONLY",
                    refund_cents=10,
                    status="REFUNDED",
                    refund_id="refund-" + oid,
                ),
                Shipment(
                    tracking_no="track-" + oid,
                    order_id=oid,
                    carrier="company",
                    status="in_transit",
                    anomaly="delayed",
                    events=[
                        {"occurred_at": NOW.isoformat(), "description": "scan"},
                        {"description": "delayed"},
                    ],
                ),
                DisputeTicket(
                    ticket_id="ticket-" + oid,
                    order_id=oid,
                    user_id=uid,
                    category="delay",
                    summary="delayed",
                    evidence_refs=["photo"],
                    status="open",
                ),
            ]
        )
    catalog.add(
        Shipment(
            tracking_no="second-parcel",
            order_id="latest",
            carrier="company",
            status="signed",
            anomaly="none",
            events=[],
        )
    )
    catalog.commit()
    return catalog


def test_user_order_summaries_filter_scope_and_sort_before_limit(orders: Session) -> None:
    results = list_user_orders(orders, "buyer")
    assert results is not None
    assert [(o.order_id, o.status, o.paid_cents) for o in results] == [
        ("latest", "DELIVERED", 300),
        ("first", "PAID", 300),
    ]
    assert list_user_orders(orders, "buyer", limit=1) == results[:1]
    assert list_user_orders(orders, "buyer", status="PAID", limit=1) == results[1:]
    assert list_user_orders(orders, "new") == ()
    assert list_user_orders(orders, "absent") is None


def test_order_detail_and_related_services_share_scoped_facts(orders: Session) -> None:
    order = get_order_detail(orders, "latest")
    assert order is not None
    assert order.delivered_at == NOW and order.version == 3
    assert [(i.item_id, i.refunded_cents) for i in order.items] == [("i1", 10), ("i2", 10)]
    assert [(p.tracking_no, p.anomaly) for p in order.shipments] == [
        ("second-parcel", "none"),
        ("track-latest", "delayed"),
    ]
    events = order.shipments[1].events
    assert [(e.description, e.occurred_at) for e in events] == [("scan", NOW), ("delayed", None)]
    assert [(a.item_id, a.refund_id) for a in order.after_sales] == [("i1", "refund-latest")]
    assert get_shipment_tracking(orders, "latest") == order.shipments
    assert list_order_after_sales(orders, "latest") == order.after_sales
    user = get_user(orders, "buyer")
    assert user is not None and (user.user_id, user.vip_level) == ("buyer", "regular")
    assert get_user(orders, "missing") is None
    assert list_user_after_sales(orders, "buyer") == order.after_sales
    assert list_user_after_sales(orders, "new") == ()
    assert list_user_after_sales(orders, "missing") is None
    tickets = list_user_disputes(orders, "buyer")
    assert tickets is not None
    assert [(t.ticket_id, t.evidence_refs) for t in tickets] == [("ticket-latest", ("photo",))]


def test_empty_children_are_distinct_from_missing_parent(orders: Session) -> None:
    existing = get_order_detail(orders, "first")
    assert existing is not None
    assert existing.items == ()
    assert existing.shipments == ()
    assert existing.after_sales == ()
    assert get_shipment_tracking(orders, "first") == ()
    assert list_order_after_sales(orders, "first") == ()
    assert list_user_disputes(orders, "new") == ()
    assert get_order_detail(orders, "missing") is None
    assert get_shipment_tracking(orders, "missing") is None
    assert list_order_after_sales(orders, "missing") is None
    assert list_user_disputes(orders, "missing") is None
