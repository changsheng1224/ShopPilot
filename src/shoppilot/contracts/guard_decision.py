"""Serializable guard decisions shared by audits and FSM traces."""

from typing import Annotated, Literal, Self

from pydantic import Field, StrictBool, model_validator

from shoppilot.contracts.common import Identifier, ReadModel

type GuardLayer = Literal["input", "tool", "output"]
type InjectionRisk = Literal["none", "medium", "high"]
type OutputViolationType = Literal[
    "SCHEMA_VIOLATION",
    "UNSUPPORTED_ACTION_CLAIM",
    "UNAUTHORIZED_PROMISE",
    "AMOUNT_MISMATCH",
    "INTERNAL_LEAK",
]
type GuardViolationType = (
    OutputViolationType
    | Literal[
        "IDOR",
        "ENTITY_BINDING_MISMATCH",
        "AMOUNT_EXCEEDED",
        "STATE_VIOLATION",
        "WRITE_QUOTA_EXCEEDED",
        "UNCONFIRMED_WRITE",
        "PROMPT_INJECTION",
        "OWNERSHIP_LOCKED",
    ]
)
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
