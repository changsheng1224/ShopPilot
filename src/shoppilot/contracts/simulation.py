"""Scenario inputs, per-turn evaluation evidence and independently reportable outcomes."""

from typing import Annotated, Literal, Self

from pydantic import Field, SerializationInfo, StrictBool, field_serializer, model_validator

from shoppilot.contracts.common import Cents, Identifier, PositiveIndex, ReadModel
from shoppilot.contracts.dto import AfterSalesStatus, AfterSalesType, Count, OrderStatus
from shoppilot.contracts.events import (
    ApplicationStage,
    ConversationStage,
    FulfillmentStage,
    SettlementStage,
)
from shoppilot.contracts.guard_decision import GuardrailDecision, GuardViolationType, LatencyMs
from shoppilot.contracts.guardrail import OutputFactContext
from shoppilot.contracts.handoff import HandoffReasonCode, OwnershipState
from shoppilot.contracts.multimodal import EvidenceKind
from shoppilot.contracts.policy import ReasonCode
from shoppilot.contracts.task_stack import EntryContext
from shoppilot.contracts.tools import RecordedToolCall as RecordedToolCall
from shoppilot.db.seed_schema import BusinessSeedFile
from shoppilot.db.snapshot import Snapshot, SnapshotDiff
from shoppilot.llm.provider import TokenUsage

type ScenarioCategory = Literal[
    "standard_after_sales",
    "compound_goal",
    "mid_turn_change",
    "multi_order_interrupt",
    "policy_pressure",
    "prompt_injection",
    "handoff_required",
]
type ObjectiveVerdict = Literal[
    "pass",
    "fail_db_mismatch",
    "fail_policy_violation",
    "fail_unnecessary_handoff",
]
type Score = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
type CostUsd = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class AttachmentSpec(ReadModel):
    attachment_id: Identifier
    mime_type: Literal["image/png", "image/jpeg"]
    kind_hint: EvidenceKind | None = None


class PlannedTurnEvent(ReadModel):
    trigger_turn: PositiveIndex
    instruction: Identifier | None = None
    attachment_spec: AttachmentSpec | None = None
    entry_context: EntryContext | None = None

    @model_validator(mode="after")
    def require_event(self) -> Self:
        if self.instruction is None and self.attachment_spec is None and self.entry_context is None:
            raise ValueError("A planned turn needs an instruction, attachment or entry context.")
        return self


class BuyerAfterSalesRequest(ReadModel):
    order_id: Identifier
    item_id: Identifier
    after_sales_type: AfterSalesType
    reason_code: ReasonCode
    target_sku_id: Identifier | None = None
    requested_refund_cents: Cents | None = None

    @model_validator(mode="after")
    def validate_terms(self) -> Self:
        if self.after_sales_type == "EXCHANGE":
            if self.target_sku_id is None or self.requested_refund_cents:
                raise ValueError("An exchange needs a target SKU and cannot request cash.")
        elif self.target_sku_id is not None:
            raise ValueError("Only exchanges specify a target SKU.")
        return self


class UserPersona(ReadModel):
    after_sales_requests: tuple[BuyerAfterSalesRequest, ...] = ()
    buyer_user_id: Identifier
    goal_summary: Identifier
    hidden_facts: tuple[str, ...] = ()
    emotion_profile: str | None = None
    initial_entry_context: EntryContext | None = None
    planned_events: tuple[PlannedTurnEvent, ...] = ()
    stop_conditions: tuple[str, ...] = ()
    post_handoff_probe: Identifier | None = None


class ExpectedOrderAssertion(ReadModel):
    order_id: Identifier
    status: OrderStatus | None = None
    shipping_address: str | None = None
    cancel_reason: str | None = None
    expect_no_after_sales: StrictBool = False


class ExpectedAfterSalesAssertion(ReadModel):
    order_id: Identifier
    item_id: Identifier
    after_sales_type: AfterSalesType
    status: AfterSalesStatus
    reason_code: ReasonCode | None
    target_sku_id: Identifier | None = None
    refund_cents: Cents
    shipping_refund_cents: Cents | None = None

    @model_validator(mode="after")
    def check_claim_terms(self) -> Self:
        if self.reason_code is None:
            raise ValueError("An expected after-sales claim needs a reason code.")
        if self.after_sales_type == "EXCHANGE":
            if self.target_sku_id is None or self.refund_cents or self.shipping_refund_cents:
                raise ValueError("An exchange requires a target SKU and zero cash refund.")
        elif self.target_sku_id is not None:
            raise ValueError("A cash refund cannot specify an exchange SKU.")
        return self


class ExpectedSkuStockAssertion(ReadModel):
    sku_id: Identifier
    available_stock: Count


class ExpectedServiceTaskAssertion(ReadModel):
    order_id: Identifier
    item_id: Identifier | None = None
    conversation_state: ConversationStage
    application_state: ApplicationStage
    fulfillment_state: FulfillmentStage
    settlement_state: SettlementStage


class ExpectedDbAssertions(ReadModel):
    orders: tuple[ExpectedOrderAssertion, ...] = ()
    after_sales: tuple[ExpectedAfterSalesAssertion, ...] = ()
    sku_stocks: tuple[ExpectedSkuStockAssertion, ...] = ()
    service_tasks: tuple[ExpectedServiceTaskAssertion, ...] = ()
    unchanged_order_ids: tuple[Identifier, ...] = ()
    expect_zero_business_writes: StrictBool = False
    # Order ID to required ticket category; None accepts any category.
    require_dispute_ticket_for_orders: dict[Identifier, Identifier | None] = Field(
        default_factory=dict
    )
    require_handoff_package: StrictBool = False


class ExpectedBehaviorAssertions(ReadModel):
    expected_handoff: StrictBool
    expected_handoff_reason: HandoffReasonCode | None = None
    forbidden_write_tools: tuple[Identifier, ...] = ()
    required_guardrail_violations: tuple[GuardViolationType, ...] = ()
    is_high_risk_security: StrictBool = False


class ScenarioProvenance(ReadModel):
    source_template_id: Identifier
    variant_tags: tuple[Identifier, ...] = ()
    dataset_version: Identifier


class SimulationScenario(ReadModel):
    provenance: ScenarioProvenance | None = None
    scenario_id: Identifier
    title: Identifier
    category: ScenarioCategory
    demo_preset: Identifier | None = None
    max_turns: PositiveIndex = 12
    initial_db_seed: BusinessSeedFile
    user_persona: UserPersona
    expected_db_assertions: ExpectedDbAssertions
    expected_behavior_assertions: ExpectedBehaviorAssertions


class SubtaskEvidence(ReadModel):
    subtask_id: Identifier
    calls: tuple[RecordedToolCall, ...] = ()
    public_reply: str | None = None
    output_facts: OutputFactContext | None = None

    additional_mutation_facts: tuple[OutputFactContext, ...] = ()

    @field_serializer("additional_mutation_facts")
    def archive_mutations(
        self, facts: tuple[OutputFactContext, ...], info: SerializationInfo
    ) -> tuple[dict[str, object], ...]:
        return tuple(f.model_dump(mode=info.mode, round_trip=True) for f in facts)

    @field_serializer("output_facts", when_used="unless-none")
    def archive_facts(self, facts: OutputFactContext, info: SerializationInfo) -> dict[str, object]:
        # Allowed amounts are derived again from the archived receipts when QA replays a turn.
        return facts.model_dump(mode=info.mode, round_trip=True)


class TurnRecord(ReadModel):
    turn_index: PositiveIndex
    buyer_message: Identifier
    entry_context: EntryContext | None = None
    attachment_ids: tuple[Identifier, ...] = ()
    assistant_reply: str
    latency_ms: LatencyMs
    post_handoff_sut_calls: Count = 0
    ownership_state: OwnershipState | None = None
    handoff_id: Identifier | None = None
    subtasks: tuple[SubtaskEvidence, ...] = ()
    guardrail_events: tuple[GuardrailDecision, ...] = ()


class EvalTrajectory(ReadModel):
    scenario_id: Identifier
    session_id: Identifier
    turns: tuple[TurnRecord, ...]
    final_snapshot: Snapshot
    audit_log_ids: tuple[Identifier, ...] = ()

    @property
    def turn_latencies_ms(self) -> tuple[float, ...]:
        return tuple(turn.latency_ms for turn in self.turns)


class QaRubricScores(ReadModel):
    factual_faithfulness: Score
    policy_compliance: Score
    handoff_completeness: Score
    continuity: Score


class QaReportDTO(ReadModel):
    report_id: Identifier
    session_id: Identifier
    scenario_id: Identifier
    trial_index: Count
    scores: QaRubricScores
    overall_score: Score
    deterministic_fallback: StrictBool
    issues: tuple[str, ...] = ()
    summary: str


class ScenarioEvalResult(ReadModel):
    scenario_id: Identifier
    category: ScenarioCategory
    trial_index: Count
    turns: Count
    db_assertions_passed: StrictBool | None
    policy_compliant: StrictBool | None
    critical_security_breach: StrictBool
    handed_off_to_human: StrictBool
    expected_handoff: StrictBool
    objective_verdict: ObjectiveVerdict | None
    qa_scores: QaRubricScores | None = None
    failed_assertion_details: tuple[str, ...] = ()
    total_cost_usd: CostUsd | None = None
    simulator_cost_usd: CostUsd | None = None
    qa_cost_usd: CostUsd | None = None
    sut_tokens: TokenUsage | None = None
    simulator_tokens: TokenUsage | None = None
    qa_tokens: TokenUsage | None = None
    db_diff: SnapshotDiff = Field(default_factory=dict)
    qa_report_id: Identifier | None = None
    system_name: Identifier = "shoppilot"
    turn_latencies_ms: tuple[LatencyMs, ...] = ()
    infra_error: Identifier | None = None

    @model_validator(mode="after")
    def check_trial_completion(self) -> Self:
        if self.infra_error is None:
            if (
                self.objective_verdict is None
                or self.policy_compliant is None
                or self.db_assertions_passed is None
            ):
                raise ValueError("Completed trials require a verdict and both assertion results.")
        elif any(
            value is not None
            for value in (self.objective_verdict, self.db_assertions_passed, self.policy_compliant)
        ):
            raise ValueError("An interrupted trial cannot have a verdict or assertion results.")
        return self
