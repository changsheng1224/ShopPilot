"""Import the complete mapped schema for Alembic and application consumers."""

from shoppilot.db.base import Base

from .catalog import Coupon, Product, Sku, UserCoupon
from .eval import EvalBatchRun, EvalTrialRecord, QaReport
from .fulfillment import AfterSales, DisputeTicket, Shipment
from .guardrail import GuardrailAuditLog
from .handoff import HandoffPackageRecord, HumanDecisionAudit, SessionMessage, SupportSession
from .idempotency import IdempotencyRecord
from .order import Order, OrderItem
from .service_task import BusinessEventRecord, ServiceTask, TaskNotification
from .user import User

__all__ = [
    "AfterSales",
    "Base",
    "BusinessEventRecord",
    "Coupon",
    "DisputeTicket",
    "EvalBatchRun",
    "EvalTrialRecord",
    "GuardrailAuditLog",
    "HandoffPackageRecord",
    "HumanDecisionAudit",
    "IdempotencyRecord",
    "Order",
    "OrderItem",
    "Product",
    "QaReport",
    "ServiceTask",
    "SessionMessage",
    "Shipment",
    "Sku",
    "SupportSession",
    "TaskNotification",
    "User",
    "UserCoupon",
]
