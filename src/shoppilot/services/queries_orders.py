from sqlalchemy import select
from sqlalchemy.orm import Session

from shoppilot.contracts.dto import (
    AfterSalesDTO,
    DisputeTicketDTO,
    OrderCandidateDTO,
    OrderDetailDTO,
    OrderItemDTO,
    OrderStatus,
    OrderSummaryDTO,
    ShipmentDTO,
    UserDTO,
)
from shoppilot.db.models import (
    AfterSales,
    DisputeTicket,
    Order,
    OrderItem,
    Product,
    Shipment,
    Sku,
    User,
)
from shoppilot.services._query_support import check_nonnegative, exists_by_id, read_views


def order_accessible_to(
    session: Session, user_id: str, order_id: str, item_ids: tuple[str, ...] = ()
) -> bool:
    owner = select(Order.order_id).where(Order.order_id == order_id, Order.user_id == user_id)
    connection = session.connection()
    if not item_ids:
        return connection.scalar(owner) is not None
    matching = select(OrderItem.item_id).where(
        OrderItem.order_id.in_(owner), OrderItem.item_id.in_(item_ids)
    )
    return set(connection.scalars(matching)) == set(item_ids)


def get_user(session: Session, user_id: str) -> UserDTO | None:
    row = (
        session.connection()
        .execute(select(User.__table__).where(User.user_id == user_id))
        .one_or_none()
    )
    return None if row is None else UserDTO.model_validate(row)


def list_user_orders(
    session: Session,
    user_id: str,
    *,
    status: OrderStatus | None = None,
    limit: int = 20,
) -> tuple[OrderSummaryDTO, ...] | None:
    check_nonnegative(limit, "limit")
    if not exists_by_id(session, User.user_id, user_id):
        return None
    orders = select(Order.__table__).where(Order.user_id == user_id)
    if status is not None:
        orders = orders.where(Order.status == status)
    return read_views(
        session,
        orders.order_by(Order.created_at.desc(), Order.order_id).limit(limit),
        OrderSummaryDTO,
    )


def list_user_order_candidates(
    session: Session,
    user_id: str,
    *,
    shop_id: str | None = None,
    order_id: str | None = None,
    limit: int = 50,
) -> tuple[OrderCandidateDTO, ...]:
    check_nonnegative(limit, "limit")
    orders = select(Order.order_id).where(Order.user_id == user_id)
    if shop_id is not None:
        orders = orders.where(Order.shop_id == shop_id)
    if order_id is not None:
        orders = orders.where(Order.order_id == order_id)
    ordering = (Order.created_at.desc(), Order.order_id)
    # An explicit order is verified even when it is older than the candidate page.
    ordered = orders.order_by(*ordering)
    page = ordered if order_id is not None else ordered.limit(limit)
    # Page orders before joining their lines so a page boundary cannot hide a sibling item.
    query = (
        select(
            Order.order_id,
            OrderItem.item_id,
            Sku.sku_id,
            Product.product_id,
            Product.name.label("product_name"),
            Product.category,
            Sku.specs,
            Order.shop_id,
            Order.status,
            OrderItem.paid_cents,
            Order.version,
            Order.created_at,
            Order.delivered_at,
        )
        .select_from(Order)
        .join(OrderItem, OrderItem.order_id == Order.order_id)
        .join(Sku, Sku.sku_id == OrderItem.sku_id)
        .join(Product, Product.product_id == Sku.product_id)
        .where(Order.order_id.in_(page))
        .order_by(*ordering, OrderItem.item_id)
    )
    return read_views(session, query, OrderCandidateDTO)


def _shipments(session: Session, order_id: str) -> tuple[ShipmentDTO, ...]:
    query = (
        select(Shipment.__table__)
        .where(Shipment.order_id == order_id)
        .order_by(Shipment.tracking_no)
    )
    return read_views(session, query, ShipmentDTO)


def _after_sales(session: Session, order_id: str) -> tuple[AfterSalesDTO, ...]:
    query = (
        select(AfterSales.__table__)
        .where(AfterSales.order_id == order_id)
        .order_by(AfterSales.after_sales_id)
    )
    return read_views(session, query, AfterSalesDTO)


def get_order_detail(session: Session, order_id: str) -> OrderDetailDTO | None:
    header = (
        session.connection()
        .execute(
            select(
                Order.order_id,
                Order.user_id,
                Order.shop_id,
                Order.status,
                Order.paid_cents,
                Order.shipping_cents,
                Order.shipping_address,
                Order.has_freight_insurance,
                Order.applied_promotions,
                Order.cancel_reason,
                Order.version,
                Order.created_at,
                Order.paid_at,
                Order.shipped_at,
                Order.delivered_at,
            ).where(Order.order_id == order_id)
        )
        .mappings()
        .one_or_none()
    )
    if header is None:
        return None
    items = (
        select(OrderItem.__table__)
        .where(OrderItem.order_id == order_id)
        .order_by(OrderItem.item_id)
    )
    return OrderDetailDTO.model_validate(
        {
            **header,
            "items": read_views(session, items, OrderItemDTO),
            "shipments": _shipments(session, order_id),
            "after_sales": _after_sales(session, order_id),
        }
    )


def get_shipment_tracking(session: Session, order_id: str) -> tuple[ShipmentDTO, ...] | None:
    if not exists_by_id(session, Order.order_id, order_id):
        return None
    return _shipments(session, order_id)


def list_order_after_sales(session: Session, order_id: str) -> tuple[AfterSalesDTO, ...] | None:
    if not exists_by_id(session, Order.order_id, order_id):
        return None
    return _after_sales(session, order_id)


def list_user_after_sales(session: Session, user_id: str) -> tuple[AfterSalesDTO, ...] | None:
    if not exists_by_id(session, User.user_id, user_id):
        return None
    query = (
        select(AfterSales.__table__)
        .join(Order, Order.order_id == AfterSales.order_id)
        .where(Order.user_id == user_id)
        .order_by(AfterSales.after_sales_id)
    )
    return read_views(session, query, AfterSalesDTO)


def list_user_disputes(session: Session, user_id: str) -> tuple[DisputeTicketDTO, ...] | None:
    if not exists_by_id(session, User.user_id, user_id):
        return None
    tickets = (
        select(DisputeTicket.__table__)
        .where(DisputeTicket.user_id == user_id)
        .order_by(DisputeTicket.ticket_id)
    )
    return read_views(session, tickets, DisputeTicketDTO)
