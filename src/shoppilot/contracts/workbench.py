"""Wire payloads for the local dual-view demonstration workbench."""

from datetime import datetime
from typing import Literal

from shoppilot.contracts.common import AgentDomain, FsmState, Identifier, PositiveIndex, ReadModel
from shoppilot.contracts.dto import AfterSalesDTO, ShipmentDTO
from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.events import ServiceTaskDTO
from shoppilot.contracts.fsm import ChatRequest
from shoppilot.contracts.guard_decision import GuardrailDecision
from shoppilot.contracts.handoff import (
    HandoffPackage,
    HandoffReasonCode,
    OwnershipState,
    SessionMessageDTO,
)
from shoppilot.contracts.multimodal import ImageAttachment, VisualEvidence
from shoppilot.contracts.pricing import CheckoutDraft
from shoppilot.contracts.simulation import ScenarioCategory
from shoppilot.contracts.task_stack import DisambiguationCard, EntryContext, TaskFrameSummary
from shoppilot.contracts.tools import ToolResult
from shoppilot.db.snapshot import Snapshot, SnapshotDiff

type DemoPresetId = Literal[
    "compound_parallel",
    "multi_order_stack",
    "guardrail_defense",
    "handoff_approval",
    "async_lifecycle",
]
type UploadKind = Literal["damaged_product", "logistics_label", "order_screenshot", "waybill"]


class WorkbenchAttachment(ReadModel):
    attachment_id: Identifier
    mime_type: Literal["image/jpeg", "image/png", "image/webp"]
    data_base64: Identifier
    kind_hint: UploadKind | None = None

    def business_image(self) -> ImageAttachment:
        hint = self.kind_hint
        return ImageAttachment(
            attachment_id=self.attachment_id,
            mime_type=self.mime_type,
            data_base64=self.data_base64,
            kind_hint="waybill"
            if hint in ("logistics_label", "waybill")
            else ("damaged_product" if hint == "damaged_product" else None),
        )


class StreamRequest(ReadModel):
    session_id: Identifier
    user_id: Identifier
    message: Identifier
    attachments: tuple[WorkbenchAttachment, ...] = ()
    entry_context: EntryContext | None = None
    wakeup_notification_id: Identifier | None = None
    resume_service_task_id: Identifier | None = None

    def chat_request(self) -> ChatRequest:
        return ChatRequest(
            **self.model_dump(exclude={"attachments"}),
            attachments=tuple(a.business_image() for a in self.attachments),
        )


class AsyncEventTargets(ReadModel):
    after_sales: tuple[AfterSalesDTO, ...]
    shipments: tuple[ShipmentDTO, ...]


class DemoPresetInfo(ReadModel):
    preset_id: DemoPresetId
    scenario_id: Identifier
    title: str
    category: ScenarioCategory
    buyer_user_id: Identifier
    goal_summary: str
    suggested_prompts: tuple[str, ...]
    initial_entry_context: EntryContext | None
    available_entries: tuple[EntryContext, ...]
    async_event_targets: AsyncEventTargets
    has_offline_script: bool


class DemoResetResponse(ReadModel):
    preset: DemoPresetInfo
    session_id: Identifier
    anchor_time: datetime
    offline_script_active: bool
    snapshot: Snapshot


class SessionMessagesResponse(ReadModel):
    session_id: Identifier
    user_id: Identifier
    ownership_state: OwnershipState
    ownership_version: PositiveIndex
    assigned_human_id: Identifier | None = None
    handoff_id: Identifier | None = None
    messages: tuple[SessionMessageDTO, ...] = ()


class FsmTransitionEvent(ReadModel):
    active_domains: tuple[AgentDomain, ...]
    start_state: FsmState | None = None
    end_state: FsmState
    allowed_tools: tuple[str, ...]
    blocked_tools: tuple[str, ...]
    bound_order_id: str | None
    bound_item_id: str | None


class PresentedEvidence(ReadModel):
    kind_hint: UploadKind | None
    simulated: bool
    evidence: VisualEvidence


class TaskStackUpdateEvent(ReadModel):
    active_frame_id: str | None
    task_stack: tuple[TaskFrameSummary, ...]
    disambiguation: DisambiguationCard | None
    pending_service_tasks: tuple[ServiceTaskDTO, ...]
    visual_evidence: tuple[PresentedEvidence, ...]


class ToolCallResultEvent(ReadModel):
    subtask_id: str
    domain: AgentDomain
    stage: Literal["prepare", "execute"]
    result: ToolResult


class GuardrailDecisionEvent(ReadModel):
    decision: GuardrailDecision


class DbDiffSnapshotEvent(ReadModel):
    diff: SnapshotDiff
    snapshot: Snapshot


class HandoffTriggeredEvent(ReadModel):
    handoff_id: str
    ownership_state: OwnershipState
    reason_code: HandoffReasonCode
    handoff: HandoffPackage | None


class CheckoutDraftEvent(ReadModel):
    draft: CheckoutDraft


class TokenChunkEvent(ReadModel):
    text: str


class StreamDoneEvent(ReadModel):
    session_id: str
    ownership_state: OwnershipState


class StreamErrorEvent(ReadModel):
    error_code: ErrorCode
    message: str
