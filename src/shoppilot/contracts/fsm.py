"""Wire and checkpoint contracts shared by the chat runtime and after-sales graph."""

from typing import Literal, Self

from pydantic import JsonValue, model_validator

from shoppilot.contracts.common import Cents, Identifier, ReadModel
from shoppilot.contracts.common import FsmState as FsmState
from shoppilot.contracts.common import PositiveIndex as PositiveIndex
from shoppilot.contracts.events import ServiceTaskDTO
from shoppilot.contracts.guard_decision import GuardrailDecision
from shoppilot.contracts.handoff import OwnershipState
from shoppilot.contracts.multi_agent import (
    DisputeEvidenceBundle,
    SubtaskOutput,
    SupervisorTurnTrace,
)
from shoppilot.contracts.multimodal import ImageAttachment
from shoppilot.contracts.policy import ReasonCode
from shoppilot.contracts.pricing import CheckoutDraft
from shoppilot.contracts.task_stack import DisambiguationCard, EntryContext, TaskFrameSummary
from shoppilot.contracts.tools import RecordedToolCall

type AfterSalesIntent = Literal["RETURN_REFUND", "REFUND_ONLY", "EXCHANGE", "CHANGE_ADDRESS"]


class ConfirmationChanges(ReadModel):
    intent: AfterSalesIntent | None = None
    order_id: Identifier | None = None
    item_id: Identifier | None = None
    reason_code: ReasonCode | None = None
    reason: Identifier | None = None
    refund_cents: Cents | None = None
    shipping_refund_cents: Cents | None = None
    target_sku_id: Identifier | None = None
    new_address: Identifier | None = None


class ConfirmationDecision(ReadModel):
    action: Literal["confirm", "modify", "cancel", "clarify"]
    changes: ConfirmationChanges | None = None

    @model_validator(mode="after")
    def check_changes(self) -> Self:
        if self.action == "modify":
            if self.changes is None or not self.changes.model_dump(exclude_none=True):
                raise ValueError("A modification requires at least one changed field.")
        elif self.changes is not None:
            raise ValueError("Only a modification can include changed fields.")
        return self


class ConfirmationSnapshot(ReadModel):
    intent: AfterSalesIntent
    order_id: Identifier
    order_version: PositiveIndex
    confirm_turn_id: PositiveIndex | None = None
    item_id: Identifier | None = None
    reason_code: ReasonCode | None = None
    reason: Identifier | None = None
    refund_cents: Cents = 0
    shipping_refund_cents: Cents = 0
    quote_hash: Identifier | None = None
    target_sku_id: Identifier | None = None
    new_address: Identifier | None = None

    @model_validator(mode="after")
    def check_intent_fields(self) -> Self:
        if self.intent == "CHANGE_ADDRESS":
            claim = (
                self.item_id,
                self.reason_code,
                self.reason,
                self.quote_hash,
                self.target_sku_id,
            )
            if (
                self.new_address is None
                or any(claim)
                or self.refund_cents
                or self.shipping_refund_cents
            ):
                raise ValueError(
                    "An address change requires a new address and no after-sales claim."
                )
            return self
        if self.new_address is not None or None in (self.item_id, self.reason_code, self.reason):
            raise ValueError("An after-sales claim requires an item and reason.")
        if self.intent == "EXCHANGE":
            if (
                self.target_sku_id is None
                or self.quote_hash
                or self.refund_cents
                or self.shipping_refund_cents
            ):
                raise ValueError("An exchange requires a target SKU and no cash quote or refund.")
        elif (
            self.target_sku_id is not None
            or self.quote_hash is None
            or "refund_cents" not in self.model_fields_set
        ):
            raise ValueError("A cash claim requires an explicit item amount and a bound quote.")
        return self


class ToolCallTrace(RecordedToolCall):
    stage: Literal["prepare", "execute"] = "execute"
    args: dict[str, JsonValue]


class NodeToolTrace(ReadModel):
    fsm_state: FsmState
    allowed_tools: tuple[Identifier, ...]
    calls: tuple[ToolCallTrace, ...] = ()
    guardrail_events: tuple[GuardrailDecision, ...] = ()
    event: str | None = None


class FsmTurnTrace(ReadModel):
    input_guard: GuardrailDecision | None = None
    turn_index: PositiveIndex
    start_state: FsmState
    end_state: FsmState
    nodes: tuple[NodeToolTrace, ...]
    bound_order_id: Identifier | None = None
    bound_item_id: Identifier | None = None


class ChatRequest(ReadModel):
    session_id: Identifier
    user_id: Identifier
    message: Identifier
    attachments: tuple[ImageAttachment, ...] = ()
    entry_context: EntryContext | None = None
    wakeup_notification_id: Identifier | None = None
    resume_service_task_id: Identifier | None = None


class ChatResponse(ReadModel):
    session_id: Identifier
    reply: Identifier
    fsm_state: FsmState
    allowed_tools: tuple[Identifier, ...]
    bound_order_id: Identifier | None = None
    bound_item_id: Identifier | None = None
    entity_id: Identifier | None = None
    trace: FsmTurnTrace | None = None
    subtasks: tuple[SubtaskOutput, ...] | None = None
    checkout_drafts: tuple[CheckoutDraft, ...] | None = None
    dispute_bundle: DisputeEvidenceBundle | None = None
    supervisor_trace: SupervisorTurnTrace | None = None
    active_frame_id: Identifier | None = None
    task_stack: tuple[TaskFrameSummary, ...] | None = None
    disambiguation: DisambiguationCard | None = None
    ownership_state: OwnershipState | None = None
    handoff_id: Identifier | None = None
    pending_service_tasks: tuple[ServiceTaskDTO, ...] | None = None
