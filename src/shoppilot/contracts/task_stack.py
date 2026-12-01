"""Task frames, planner clues and entry context shared by the chat domains."""

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, StrictBool, model_validator

from shoppilot.contracts.common import (
    AgentDomain,
    Cents,
    FsmState,
    Identifier,
    PositiveIndex,
    ReadModel,
)
from shoppilot.contracts.dto import Count, OrderStatus

type TaskFrameStatus = Literal[
    "active", "suspended", "completed", "cancelled", "escalated", "error"
]
type EntryType = Literal["platform", "shop", "product", "order"]


class EntityBinding(ReadModel):
    order_id: Identifier | None = None
    item_id: Identifier | None = None
    sku_id: Identifier | None = None
    product_id: Identifier | None = None
    shop_id: Identifier | None = None
    order_version: PositiveIndex | None = None
    confirmed_by_user: StrictBool = False
    binding_source: (
        Literal["explicit_id", "entry_context", "disambiguation", "inferred_unique"] | None
    ) = None

    @model_validator(mode="after")
    def check_order_fields(self) -> Self:
        if self.order_id is None and (self.item_id is not None or self.order_version is not None):
            raise ValueError("An order item or version requires an order ID.")
        return self


class EntryContext(ReadModel):
    entry_type: EntryType
    shop_id: Identifier | None = None
    product_id: Identifier | None = None
    sku_id: Identifier | None = None
    order_id: Identifier | None = None
    item_id: Identifier | None = None

    @model_validator(mode="after")
    def check_entry_fields(self) -> Self:
        if self.entry_type == "order":
            valid = self.order_id is not None and not any(
                (self.shop_id, self.product_id, self.sku_id)
            )
        elif self.entry_type == "product":
            valid = self.product_id is not None and not any((self.order_id, self.item_id))
        else:
            valid = (self.entry_type == "shop") == (self.shop_id is not None) and not any(
                (self.product_id, self.sku_id, self.order_id, self.item_id)
            )
        if not valid:
            raise ValueError(f"Entity identifiers do not match the {self.entry_type} entry.")
        return self


class EntityClues(ReadModel):
    explicit_order_id: Identifier | None = None
    explicit_item_id: Identifier | None = None
    selected_option_id: Identifier | None = None
    product_keyword: Identifier | None = None
    spec_keyword: Identifier | None = None
    price_hint_cents: Cents | None = None
    time_hint: Literal["today", "yesterday", "last_week", "recent"] | None = None
    status_hint: OrderStatus | None = None
    refers_to_current_frame: StrictBool = False
    refers_to_suspended_frame: StrictBool = False


class TaskFrame(ReadModel):
    frame_id: Identifier
    domain: AgentDomain
    goal: Identifier
    binding: EntityBinding = Field(default_factory=EntityBinding)
    status: TaskFrameStatus = "active"
    reconfirm_required: StrictBool = False
    suspended_at_turn: PositiveIndex | None = None
    suspended_at: datetime | None = None
    write_epoch_at_suspend: Count | None = None
    domain_state: dict[str, JsonValue] = Field(default_factory=dict)


class TaskFrameSummary(ReadModel):
    frame_id: Identifier
    domain: AgentDomain
    goal: Identifier
    status: TaskFrameStatus
    fsm_state: FsmState
    binding: EntityBinding

    @classmethod
    def from_frame(cls, frame: TaskFrame) -> Self:
        if frame.domain == "after_sales" and "fsm_state" in frame.domain_state:
            state = frame.domain_state["fsm_state"]
        elif frame.domain == "order" and frame.domain_state.get("order_card"):
            state = "AWAITING_USER_CONFIRM"
        elif frame.status == "escalated":
            state = "ESCALATED"
        elif frame.status == "completed":
            state = "SETTLED"
        else:
            state = "INIT"
        return cls.model_validate(
            {
                "frame_id": frame.frame_id,
                "domain": frame.domain,
                "goal": frame.goal,
                "status": frame.status,
                "fsm_state": state,
                "binding": frame.binding,
            }
        )


class DisambiguationOption(ReadModel):
    option_id: Identifier
    order_id: Identifier
    item_id: Identifier
    sku_id: Identifier
    product_name: Identifier
    specs_summary: str
    order_status: OrderStatus
    paid_cents: Cents
    created_at: datetime


class DisambiguationCard(ReadModel):
    frame_id: Identifier
    domain: AgentDomain
    reason: Identifier
    prompt: Identifier
    options: Annotated[tuple[DisambiguationOption, ...], Field(min_length=2)]
