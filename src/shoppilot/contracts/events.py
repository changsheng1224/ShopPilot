"""Four-stage service tasks, business events and buyer or desk notifications."""

from datetime import datetime
from typing import Literal, Self

from pydantic import StrictBool, model_validator

from shoppilot.contracts.common import AgentDomain, Cents, Identifier, PositiveIndex, ReadModel

type ConversationStage = Literal["ACTIVE", "CLOSED"]
type ApplicationStage = Literal["NOT_APPLIED", "APPLIED", "REJECTED"]
type FulfillmentStage = Literal["NONE", "RETURNING", "RECEIVED", "COMPLETED", "EXCEPTION"]
type SettlementStage = Literal["NONE", "PENDING", "CREDITED"]
type BusinessEventType = Literal[
    "LOGISTICS_EXCEPTION", "RETURN_PARCEL_SIGNED", "MERCHANT_APPROVED", "REFUND_CREDITED"
]
type ShipmentAnomaly = Literal["delayed", "lost", "damaged"]
type NotificationAudience = Literal["buyer", "human_desk"]


class ServiceTaskDTO(ReadModel):
    task_id: Identifier
    user_id: Identifier
    session_id: Identifier | None = None
    order_id: Identifier | None = None
    item_id: Identifier | None = None
    after_sales_id: Identifier | None = None
    ticket_id: Identifier | None = None
    domain: AgentDomain
    goal: str
    conversation_state: ConversationStage
    application_state: ApplicationStage
    fulfillment_state: FulfillmentStage
    settlement_state: SettlementStage
    order_version_snapshot: PositiveIndex
    summary: str
    updated_at: datetime


class BusinessEventRequest(ReadModel):
    event_id: Identifier
    event_type: BusinessEventType
    occurred_at: datetime
    order_id: Identifier | None = None
    after_sales_id: Identifier | None = None
    tracking_no: Identifier | None = None
    anomaly: ShipmentAnomaly | None = None
    refund_cents: Cents | None = None
    detail: str | None = None

    @model_validator(mode="after")
    def check_type_fields(self) -> Self:
        if self.event_type == "LOGISTICS_EXCEPTION" and not (
            self.order_id and self.tracking_no and self.anomaly
        ):
            raise ValueError("A logistics exception requires order_id, tracking_no and anomaly.")
        if self.event_type in ("MERCHANT_APPROVED", "RETURN_PARCEL_SIGNED"):
            if self.after_sales_id is None:
                raise ValueError(f"{self.event_type} requires after_sales_id.")
        if self.event_type == "REFUND_CREDITED" and (
            self.after_sales_id is None or self.refund_cents is None
        ):
            raise ValueError("REFUND_CREDITED requires after_sales_id and refund_cents.")
        return self


class TaskNotificationDTO(ReadModel):
    notification_id: Identifier
    event_id: Identifier
    task_id: Identifier
    session_id: Identifier | None = None
    user_id: Identifier
    audience: NotificationAudience
    message: str
    read_at: datetime | None = None
    created_at: datetime


class BusinessEventResult(ReadModel):
    event_id: Identifier
    replayed: StrictBool
    service_task: ServiceTaskDTO | None = None
    notification: TaskNotificationDTO | None = None
