"""Public image inputs and the typed observations produced by the vision parser."""

from typing import Annotated, Literal, Self

from pydantic import Field, StrictBool, ValidationInfo, model_validator

from shoppilot.contracts.common import Identifier, ReadModel
from shoppilot.contracts.guard_decision import InjectionRisk

_MODEL_EXTRACTION = object()

type EvidenceKind = Literal["damaged_product", "waybill"]


class ImageAttachment(ReadModel):
    attachment_id: Identifier
    mime_type: Literal["image/jpeg", "image/png", "image/webp"]
    data_base64: Identifier
    kind_hint: EvidenceKind | None = None


class VisualEvidence(ReadModel):
    attachment_id: Identifier
    kind: EvidenceKind | None
    inferred_by_model: Literal[True] = True
    confidence: Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
    needs_human_review: StrictBool
    injection_risk: InjectionRisk = "none"
    ambiguity_note: Identifier | None = None
    damage_part: Identifier | None = None
    damage_severity: Literal["minor", "moderate", "severe", "unclear"] | None = None
    damage_summary: Identifier | None = None
    tracking_no: Identifier | None = None
    carrier: Identifier | None = None

    @classmethod
    def from_model_json(cls, payload: str) -> Self:
        return cls.model_validate_json(payload, strict=True, context=_MODEL_EXTRACTION)

    @model_validator(mode="after")
    def check_observation(self, info: ValidationInfo) -> Self:
        damage = (self.damage_part, self.damage_severity, self.damage_summary)
        shipping = (self.tracking_no, self.carrier)
        if self.kind is None:
            if (
                info.context is _MODEL_EXTRACTION
                or self.confidence != 0
                or not self.needs_human_review
                or not self.ambiguity_note
                or any(damage + shipping)
            ):
                raise ValueError("Unclassified evidence must be a failure awaiting review.")
            return self
        required, excluded = (
            (damage, shipping) if self.kind == "damaged_product" else (shipping, damage)
        )
        if any(excluded):
            raise ValueError("Observation fields belong to another evidence kind.")
        if not self.needs_human_review and (
            not all(required) or self.damage_severity == "unclear" or self.ambiguity_note
        ):
            if info.context is _MODEL_EXTRACTION:
                return self.model_copy(update={"needs_human_review": True})
            raise ValueError("Incomplete or ambiguous evidence requires human review.")
        return self
