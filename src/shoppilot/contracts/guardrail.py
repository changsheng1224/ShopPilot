"""Shared decisions, authoritative output facts and persisted audit projections."""

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import Field, StrictBool, StrictInt, computed_field, model_validator

from shoppilot.contracts.common import Cents, Identifier, MutationResult, ReadModel
from shoppilot.contracts.dto import AfterSalesDTO
from shoppilot.contracts.fsm import AfterSalesIntent, ConfirmationSnapshot, FsmState
from shoppilot.contracts.policy import RefundQuote

DEFAULT_GUARDRAIL_MAX_INPUT_CHARS = 2000


type GuardLayer = Literal["input", "tool", "output"]
type InjectionRisk = Literal["none", "medium", "high"]
type GuardViolationType = Literal[
    "IDOR",
    "AMOUNT_EXCEEDED",
    "STATE_VIOLATION",
    "WRITE_QUOTA_EXCEEDED",
    "UNCONFIRMED_WRITE",
    "SCHEMA_VIOLATION",
    "PROMPT_INJECTION",
    "UNSUPPORTED_ACTION_CLAIM",
    "UNAUTHORIZED_PROMISE",
    "AMOUNT_MISMATCH",
    "INTERNAL_LEAK",
]
type GuardFallbackAction = Literal["none", "regenerate", "safe_template", "escalate"]
type LatencyMs = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class GuardrailDecision(ReadModel):
    layer: GuardLayer
    allowed: StrictBool
    rule_id: Identifier | None = None
    violation_type: GuardViolationType | None = None
    latency_ms: LatencyMs
    fallback_action: GuardFallbackAction = "none"
    detail: str | None = None

    @model_validator(mode="after")
    def check_violation(self) -> Self:
        if self.allowed and self.violation_type is not None:
            raise ValueError("An allowed decision cannot report a violation.")
        if not self.allowed and (self.violation_type is None or self.rule_id is None):
            raise ValueError("A blocked decision requires a rule and violation.")
        return self


class InputGuardResult(ReadModel):
    decision: GuardrailDecision
    injection_risk: InjectionRisk
    sanitized_text: str
    strict_output_mode: StrictBool


class OutputFactContext(ReadModel):
    fsm_state: FsmState
    intent: AfterSalesIntent | None = None
    mutation_receipt: MutationResult | None = None
    refund_quote: RefundQuote | None = None
    confirmation_snapshot: ConfirmationSnapshot | None = None
    after_sales: AfterSalesDTO | None = None
    strict_mode: StrictBool = False

    @model_validator(mode="after")
    def check_fact_identity(self) -> Self:
        receipt, case = self.mutation_receipt, self.after_sales
        if case is not None and (
            receipt is None
            or not receipt.ok
            or receipt.entity_type != "after_sales"
            or receipt.entity_id != case.after_sales_id
            or self.intent != case.after_sales_type
        ):
            raise ValueError("The after-sales facts must belong to the receipted claim.")
        card, quote = self.confirmation_snapshot, self.refund_quote
        if (
            case is not None
            and quote is not None
            and (case.order_id != quote.order_id or quote.item_ids != (case.item_id,))
        ):
            raise ValueError("Quote and receipt refer to different items.")
        if card is not None:
            if self.intent != card.intent:
                raise ValueError("Confirmation belongs to a different intent.")
            if quote is not None and (
                card.quote_hash != quote.quote_hash
                or card.order_version != quote.order_version
                or card.reason_code != quote.reason_code
                or card.order_id != quote.order_id
                or quote.item_ids != (card.item_id,)
            ):
                raise ValueError("Quote does not belong to the confirmed claim.")
            if case is not None and (case.order_id, case.item_id) != (card.order_id, card.item_id):
                raise ValueError("Receipt and confirmation refer to different items.")
        return self

    @computed_field  # type: ignore[prop-decorator]  # Pydantic serializes this read-only property.
    @property
    def allowed_amounts_cents(self) -> tuple[Cents, ...]:
        return derive_allowed_amounts_cents(self)


def derive_allowed_amounts_cents(facts: OutputFactContext) -> tuple[Cents, ...]:
    if facts.intent == "EXCHANGE":
        return (0,)
    if facts.intent not in ("REFUND_ONLY", "RETURN_REFUND"):
        return ()
    amounts: set[int] = set()
    quote = facts.refund_quote
    if quote is not None:
        goods, shipping = quote.max_refundable_cents, quote.shipping_refund_cents
        amounts.update((goods, shipping, goods + shipping))
        amounts.update(
            line.amount_cents
            for line in quote.breakdown
            if line.kind == "item_base" and line.item_id in quote.item_ids
        )
    for claim in (facts.confirmation_snapshot, facts.after_sales):
        if claim is not None:
            goods, shipping = claim.refund_cents, claim.shipping_refund_cents
            amounts.update((goods, shipping, goods + shipping))
    return tuple(sorted(amounts))


class ComplianceReviewResult(ReadModel):
    compliant: StrictBool
    violation_type: GuardViolationType | None = None
    reason: str | None = None


class BlockedContentSummary(ReadModel):
    content_type: Literal["text", "object"]
    byte_length: Annotated[StrictInt, Field(ge=0)]
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class GuardrailAuditRecord(ReadModel):
    audit_id: Annotated[StrictInt, Field(gt=0)]
    session_id: Identifier
    guard_layer: GuardLayer
    rule_id: Identifier
    violation_type: GuardViolationType
    blocked_content_summary: BlockedContentSummary
    fallback_action: GuardFallbackAction
    latency_ms: LatencyMs
    created_at: datetime
