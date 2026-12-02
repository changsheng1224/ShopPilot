"""Ownership, handoff packages and human-desk requests."""

from datetime import datetime
from typing import Literal, Self

from pydantic import JsonValue, StrictBool, model_validator

from shoppilot.contracts.common import Cents, Identifier, PositiveIndex, ReadModel
from shoppilot.contracts.events import TaskNotificationDTO

type OwnershipState = Literal["AI_ACTIVE", "PENDING_HANDOFF", "HUMAN_OWNED", "RESOLVED"]
type HandoffReasonCode = Literal[
    "NEGATIVE_SENTIMENT", "AMOUNT_EXCEEDED", "DISPUTE_ARBITRATION", "REPEATED_FAILURE"
]
type MessageSender = Literal["buyer", "ai_agent", "human_agent", "system"]
type HumanDecision = Literal["approve", "reject", "return_to_ai", "resolve"]


class SessionOwnershipDTO(ReadModel):
    session_id: Identifier
    user_id: Identifier
    ownership_state: OwnershipState
    assigned_human_id: Identifier | None = None
    ownership_version: PositiveIndex
    handoff_reason_code: HandoffReasonCode | None = None
    updated_at: datetime


class SessionMessageDTO(ReadModel):
    message_id: Identifier
    session_id: Identifier
    sender: MessageSender
    sender_id: Identifier
    content: str
    created_at: datetime


class HandoffPackage(ReadModel):
    handoff_id: Identifier
    session_id: Identifier
    user_id: Identifier
    reason_code: HandoffReasonCode
    customer_summary: str
    bound_entities: tuple[JsonValue, ...] = ()
    task_frames: tuple[JsonValue, ...] = ()
    order_snapshots: tuple[JsonValue, ...] = ()
    shipment_snapshots: tuple[JsonValue, ...] = ()
    policy_hits: tuple[JsonValue, ...] = ()
    evidence_items: tuple[JsonValue, ...] = ()
    pending_decision: JsonValue | None = None
    suggested_actions: tuple[str, ...] = ()
    deterministic_fallback: StrictBool
    created_at: datetime


class ClaimSessionRequest(ReadModel):
    human_agent_id: Identifier
    expected_version: PositiveIndex


class HumanReplyRequest(ReadModel):
    human_agent_id: Identifier
    message: Identifier


class HumanDecideRequest(ReadModel):
    human_agent_id: Identifier
    decision: HumanDecision
    reason: Identifier
    approved_refund_cents: Cents | None = None
    message_to_buyer: Identifier | None = None

    @model_validator(mode="after")
    def check_approval_amount(self) -> Self:
        if self.decision == "approve" and self.approved_refund_cents is None:
            raise ValueError("An approval must name approved_refund_cents.")
        if self.decision != "approve" and self.approved_refund_cents is not None:
            raise ValueError("Only an approval may name approved_refund_cents.")
        return self


class HumanDecisionAuditDTO(ReadModel):
    approval_id: Identifier
    session_id: Identifier
    handoff_id: Identifier
    human_agent_id: Identifier
    decision: HumanDecision
    reason: Identifier
    approved_refund_cents: Cents | None = None
    created_at: datetime


class DeskQueueItem(SessionOwnershipDTO):
    handoff: HandoffPackage | None = None
    messages: tuple[SessionMessageDTO, ...] = ()
    unread_notifications: tuple[TaskNotificationDTO, ...] = ()
