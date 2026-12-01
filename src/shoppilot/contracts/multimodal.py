"""Public image inputs and the typed observations produced by the vision parser."""

from typing import Annotated, Literal, Self

from pydantic import Field, StrictBool, model_validator

from shoppilot.contracts.common import Identifier, ReadModel

type EvidenceKind = Literal["damaged_product", "waybill"]


class ImageAttachment(ReadModel):
    attachment_id: Identifier
    mime_type: Literal["image/jpeg", "image/png", "image/webp"]
    data_base64: Identifier
    kind_hint: EvidenceKind | None = None


class VisualEvidence(ReadModel):
    attachment_id: Identifier
    kind: EvidenceKind
    inferred_by_model: Literal[True] = True
    confidence: Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
    needs_human_review: StrictBool
    ambiguity_note: Identifier | None = None
    damage_part: Identifier | None = None
    damage_severity: Literal["minor", "moderate", "severe", "unclear"] | None = None
    damage_summary: Identifier | None = None
    tracking_no: Identifier | None = None
    carrier: Identifier | None = None

    @model_validator(mode="after")
    def check_observation(self) -> Self:
        damage = (self.damage_part, self.damage_severity, self.damage_summary)
        shipping = (self.tracking_no, self.carrier)
        required, excluded = (
            (damage, shipping) if self.kind == "damaged_product" else (shipping, damage)
        )
        if any(excluded):
            raise ValueError("Observation fields belong to another evidence kind.")
        if not self.needs_human_review and (
            not all(required) or self.damage_severity == "unclear" or self.ambiguity_note
        ):
            raise ValueError("Incomplete or ambiguous evidence requires human review.")
        return self
