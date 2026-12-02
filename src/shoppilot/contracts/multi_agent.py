"""Wire contracts for dispatch, isolated task slots and supervisor diagnostics."""

from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, StrictInt, model_validator

from shoppilot.contracts.common import AgentDomain as AgentDomain
from shoppilot.contracts.common import Cents, Identifier, MutationResult, ReadModel
from shoppilot.contracts.dto import OrderDetailDTO, ShipmentDTO
from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.guard_decision import GuardrailDecision
from shoppilot.contracts.multimodal import VisualEvidence
from shoppilot.contracts.pricing import CheckoutDraft
from shoppilot.contracts.task_stack import EntityClues
from shoppilot.contracts.tools import ToolResult

type SubtaskStatus = Literal[
    "active", "completed", "awaiting_user", "escalated", "abandoned", "error"
]


class SubtaskSpec(ReadModel):
    subtask_id: Identifier
    domain: AgentDomain
    goal: Identifier
    entity_clues: EntityClues | None = None
    shared_facts: dict[str, JsonValue] = Field(default_factory=dict)


class TaskDispatchPlan(ReadModel):
    action: Literal[
        "clarify",
        "dispatch",
        "continue",
        "interrupt_push",
        "resume_frame",
        "abandon_subtask",
        "close_frame",
    ]
    clarification_question: Identifier | None = None
    subtasks: tuple[SubtaskSpec, ...] = ()
    abandoned_subtask_ids: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def check_action(self) -> Self:
        ids = [s.subtask_id for s in self.subtasks]
        closed = self.abandoned_subtask_ids
        if (
            len(set(ids)) != len(ids)
            or len(set(closed)) != len(closed)
            or set(ids).intersection(closed)
        ):
            raise ValueError("Each task has one disposition in a plan.")
        question = self.clarification_question
        if self.action == "clarify":
            valid = question is not None and not ids and not closed
        elif self.action in ("dispatch", "continue"):
            valid = bool(ids) and not closed and question is None
        elif self.action in ("interrupt_push", "resume_frame"):
            valid = len(ids) == 1 and not closed and question is None
        else:
            valid = bool(closed) and question is None
        if not valid:
            raise ValueError("Dispatch action and payload disagree.")
        return self


class DisputeEvidenceBundle(ReadModel):
    dispute_type: Identifier
    order_id: Identifier
    user_id: Identifier
    buyer_claim: Identifier
    order_snapshot: OrderDetailDTO
    shipment_snapshots: tuple[ShipmentDTO, ...]
    visual_evidences: tuple[VisualEvidence, ...] = ()
    policy_hits: tuple[str, ...] = ()
    missing_evidence: tuple[Identifier, ...] = ()
    ticket_id: Identifier | None = None

    @model_validator(mode="after")
    def check_ownership(self) -> Self:
        if (self.order_snapshot.order_id, self.order_snapshot.user_id) != (
            self.order_id,
            self.user_id,
        ):
            raise ValueError("Dispute evidence belongs to another order or buyer.")
        if any(s.order_id != self.order_id for s in self.shipment_snapshots):
            raise ValueError("Shipment belongs to another order.")
        return self


class SubtaskOutput(ReadModel):
    subtask_id: Identifier
    domain: AgentDomain
    status: SubtaskStatus
    structured_facts: dict[str, JsonValue] = Field(default_factory=dict)
    user_action_needed: Identifier | None = None
    draft_message: str
    allowed_amounts_cents: tuple[Cents, ...] = ()
    mutation_receipt: MutationResult | None = None
    checkout_draft: CheckoutDraft | None = None
    dispute_bundle: DisputeEvidenceBundle | None = None
    error_code: ErrorCode | None = None

    @model_validator(mode="after")
    def check_domain_result(self) -> Self:
        if self.checkout_draft is not None and self.domain != "sales":
            raise ValueError("Only the sales domain produces checkout drafts.")
        if self.dispute_bundle is not None and self.domain != "dispute":
            raise ValueError("Only the dispute domain produces dispute bundles.")
        if self.domain == "sales" and self.mutation_receipt is not None:
            raise ValueError("Sales has no write tools.")
        if (self.status == "error") != (self.error_code is not None):
            raise ValueError("A failed task requires an error code.")
        return self


class SubtaskSlot(ReadModel):
    subtask_id: Identifier
    domain: AgentDomain
    status: SubtaskStatus
    goal: Identifier
    order_id: Identifier | None = None
    item_id: Identifier | None = None
    sku_id: Identifier | None = None
    shop_id: Identifier | None = None
    order_version: Annotated[StrictInt, Field(gt=0)] | None = None
    domain_state: dict[str, JsonValue] = Field(default_factory=dict)


class SpecialistTrace(ReadModel):
    subtask_id: Identifier
    domain: AgentDomain
    status: SubtaskStatus
    calls: tuple[ToolResult, ...] = ()
    prepare_call_indices: tuple[int, ...] = ()
    guardrail_events: tuple[GuardrailDecision, ...] = ()
    error_code: ErrorCode | None = None


class SupervisorTurnTrace(ReadModel):
    turn_index: Annotated[StrictInt, Field(gt=0)]
    plan: TaskDispatchPlan | None = None
    subtasks: tuple[SpecialistTrace, ...] = ()
    guardrail_events: tuple[GuardrailDecision, ...] = ()
