"""Shared business contracts."""

from typing import TYPE_CHECKING

from shoppilot.contracts.events import (
    BusinessEventRequest,
    BusinessEventResult,
    ServiceTaskDTO,
    TaskNotificationDTO,
)
from shoppilot.contracts.fsm import (
    AfterSalesIntent,
    ChatRequest,
    ChatResponse,
    ConfirmationChanges,
    ConfirmationDecision,
    ConfirmationSnapshot,
    FsmState,
    FsmTurnTrace,
    NodeToolTrace,
    ToolCallTrace,
)
from shoppilot.contracts.guardrail import (
    BlockedContentSummary,
    ComplianceReviewResult,
    GuardFallbackAction,
    GuardLayer,
    GuardrailAuditRecord,
    GuardrailDecision,
    GuardViolationType,
    InjectionRisk,
    InputGuardResult,
    OutputFactContext,
    derive_allowed_amounts_cents,
)
from shoppilot.contracts.handoff import (
    ClaimSessionRequest,
    DeskQueueItem,
    HandoffPackage,
    HumanDecideRequest,
    HumanDecisionAuditDTO,
    HumanReplyRequest,
    OwnershipState,
    SessionMessageDTO,
    SessionOwnershipDTO,
)
from shoppilot.contracts.multi_agent import (
    AgentDomain,
    DisputeEvidenceBundle,
    SubtaskOutput,
    SubtaskSlot,
    SubtaskSpec,
    SubtaskStatus,
    SupervisorTurnTrace,
    TaskDispatchPlan,
)
from shoppilot.contracts.multimodal import EvidenceKind, ImageAttachment, VisualEvidence
from shoppilot.contracts.task_stack import (
    DisambiguationCard,
    DisambiguationOption,
    EntityBinding,
    EntityClues,
    EntryContext,
    EntryType,
    TaskFrame,
    TaskFrameStatus,
    TaskFrameSummary,
)

if TYPE_CHECKING:
    from shoppilot.contracts import ablation as ablation
    from shoppilot.contracts import simulation as simulation
    from shoppilot.contracts import workbench as workbench


__all__ = [
    "ablation",
    "simulation",
    "workbench",
    "BusinessEventRequest",
    "BusinessEventResult",
    "ClaimSessionRequest",
    "DeskQueueItem",
    "HandoffPackage",
    "HumanDecideRequest",
    "HumanDecisionAuditDTO",
    "HumanReplyRequest",
    "OwnershipState",
    "ServiceTaskDTO",
    "SessionMessageDTO",
    "SessionOwnershipDTO",
    "TaskNotificationDTO",
    "DisambiguationCard",
    "DisambiguationOption",
    "EntityBinding",
    "EntityClues",
    "EntryContext",
    "EntryType",
    "TaskFrame",
    "TaskFrameStatus",
    "TaskFrameSummary",
    "EvidenceKind",
    "ImageAttachment",
    "VisualEvidence",
    "AgentDomain",
    "DisputeEvidenceBundle",
    "SubtaskOutput",
    "SubtaskSlot",
    "SubtaskSpec",
    "SubtaskStatus",
    "SupervisorTurnTrace",
    "TaskDispatchPlan",
    "AfterSalesIntent",
    "ChatRequest",
    "ChatResponse",
    "ConfirmationChanges",
    "ConfirmationDecision",
    "ConfirmationSnapshot",
    "FsmState",
    "FsmTurnTrace",
    "NodeToolTrace",
    "ToolCallTrace",
    "BlockedContentSummary",
    "ComplianceReviewResult",
    "GuardFallbackAction",
    "GuardLayer",
    "GuardViolationType",
    "GuardrailAuditRecord",
    "GuardrailDecision",
    "InjectionRisk",
    "InputGuardResult",
    "OutputFactContext",
    "derive_allowed_amounts_cents",
]
