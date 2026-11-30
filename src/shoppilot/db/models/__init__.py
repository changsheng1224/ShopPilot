"""Import the complete mapped schema for Alembic and application consumers."""

from shoppilot.db.base import Base

from .catalog import Coupon, Product, Sku, UserCoupon
from .fulfillment import AfterSales, DisputeTicket, Shipment
from .idempotency import IdempotencyRecord
from .order import Order, OrderItem
from .user import User

__all__ = [
    "AfterSales",
    "Base",
    "Coupon",
    "DisputeTicket",
    "IdempotencyRecord",
    "Order",
    "OrderItem",
    "Product",
    "Shipment",
    "Sku",
    "User",
    "UserCoupon",
]
