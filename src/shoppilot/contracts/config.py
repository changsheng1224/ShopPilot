"""Shared, immutable commerce policy settings."""

from collections.abc import Mapping
from importlib.resources import files
from types import MappingProxyType
from typing import Annotated, Self

import yaml
from pydantic import AfterValidator, Field, PlainSerializer, StrictBool, StrictInt, model_validator

from shoppilot.contracts.common import Cents, Identifier, ReadModel
from shoppilot.contracts.policy import ReasonCode

type PositiveInt = Annotated[StrictInt, Field(gt=0)]
type PayRate = Annotated[StrictInt, Field(ge=0, le=10_000)]


class PolicyConfig(ReadModel):
    return_window_days: PositiveInt
    quality_warranty_days: PositiveInt
    auto_refund_max_cents: Cents
    non_returnable_tags: frozenset[Identifier]
    non_returnable_categories: frozenset[Identifier]
    quality_reason_codes: frozenset[ReasonCode]
    human_review_reason_codes: frozenset[ReasonCode]
    vip_pay_rate_bps: Annotated[
        Mapping[Identifier, PayRate],
        AfterValidator(MappingProxyType),
        PlainSerializer(dict, return_type=dict[str, int]),
    ]
    clawback_broken_full_reduction: StrictBool
    min_payable_cents: Cents
    quote_ttl_minutes: PositiveInt

    @model_validator(mode="after")
    def validate_windows(self) -> Self:
        if self.quality_warranty_days < self.return_window_days:
            raise ValueError("The warranty must cover the return window.")
        return self


def load_policy_config() -> PolicyConfig:
    resource = files("shoppilot.contracts").joinpath("commerce_rules.yaml")
    return PolicyConfig.model_validate(yaml.safe_load(resource.read_text(encoding="utf-8")))
