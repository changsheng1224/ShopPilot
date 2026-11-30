from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from pydantic import ValidationError

from shoppilot.contracts.common import ApiErrorResponse, MutationResult
from shoppilot.contracts.dto import CouponDTO, ProductDTO, SkuDTO
from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.policy import EligibilityResult, RefundBreakdownLine, RefundQuote
from shoppilot.contracts.pricing import CheckoutDraft, PriceQuote
from shoppilot.contracts.tools import ToolResult


def catalog_row(price: object) -> dict[str, object]:
    return {
        "product_id": "headphones",
        "shop_id": "audio",
        "name": "Headphones",
        "category": "audio",
        "return_policy_tag": "seven_day_no_reason",
        "skus": [
            {
                "sku_id": "black",
                "product_id": "headphones",
                "price_cents": price,
                "available_stock": 3,
                "frozen_stock": 0,
            }
        ],
    }


@pytest.mark.parametrize("price", [100.0, "100", True, -1])
def test_invalid_money_is_rejected_in_nested_dto(price: object) -> None:
    with pytest.raises(ValidationError) as invalid:
        ProductDTO.model_validate(catalog_row(price))
    assert invalid.value.errors()[0]["loc"] == ("skus", 0, "price_cents")


def test_catalog_is_read_only_after_validation() -> None:
    product = ProductDTO.model_validate(catalog_row(0))
    assert isinstance(product.skus, tuple)
    sku = product.skus[0]
    assert sku.price_cents == 0
    with pytest.raises(ValidationError) as immutable:
        sku.price_cents = 250  # type: ignore[misc]  # Exercise runtime read-only enforcement.
    assert immutable.value.errors()[0]["type"] == "frozen_instance"


@pytest.mark.parametrize("bad_id", ["", "  ", 5])
def test_invalid_entity_identity_is_rejected(bad_id: object) -> None:
    with pytest.raises(ValidationError) as invalid:
        SkuDTO.model_validate(
            {
                "sku_id": bad_id,
                "product_id": "headphones",
                "price_cents": 90,
                "available_stock": 4,
                "frozen_stock": 2,
            }
        )
    assert invalid.value.errors()[0]["loc"] == ("sku_id",)


def test_replayed_receipt_keeps_identity_across_serialization() -> None:
    result = MutationResult.model_validate_json(
        '{"ok":true,"idempotency_key":"buyer:001","entity_id":"0007",'
        '"entity_type":"order","new_version":2,"replayed":true}'
    )
    assert result.entity_id == "0007"
    assert result.idempotency_key == "buyer:001"
    assert result.replayed
    assert MutationResult.model_validate_json(result.model_dump_json()) == result


def test_public_error_code_survives_serialization() -> None:
    response = ApiErrorResponse(error_code=ErrorCode.VERSION_CONFLICT, message="Stale order.")
    assert response.model_dump(mode="json") == {
        "error_code": "VERSION_CONFLICT",
        "message": "Stale order.",
        "detail": None,
    }


def test_sku_specs_are_read_only_and_serialize_as_json_object() -> None:
    sku = SkuDTO.model_validate(
        {
            "sku_id": "black",
            "product_id": "headphones",
            "price_cents": 1000,
            "available_stock": 2,
            "frozen_stock": 0,
            "specs": {"color": "black", "size": "std"},
        }
    )
    assert sku.specs == {"color": "black", "size": "std"}
    assert isinstance(sku.specs, Mapping)
    with pytest.raises(TypeError):
        cast(dict[str, str], sku.specs)["color"] = "white"
    assert sku.model_dump(mode="json")["specs"] == {"color": "black", "size": "std"}


def test_v02_policy_pricing_and_tool_contracts_enforce_cents_and_shape() -> None:
    now = datetime(2026, 1, 15, 12, tzinfo=UTC)
    coupon = CouponDTO(
        coupon_id="c1",
        coupon_type="shop",
        shop_id="audio",
        applicable_category="audio",
        min_spend_cents=1000,
        discount_cents=200,
        valid_from=now,
        valid_until=now + timedelta(days=1),
    )
    assert (coupon.shop_id, coupon.applicable_category) == ("audio", "audio")
    decision = EligibilityResult(
        eligible=True,
        decision="allow",
        policy_rule_id="RETURN_WITHIN_WINDOW",
        explanation="Within 7-day return window.",
        facts={"elapsed_hours": 72},
    )
    assert decision.decision == "allow"
    quote = RefundQuote(
        order_id="o1",
        order_version=1,
        item_ids=("i1",),
        reason_code="NO_REASON",
        max_refundable_cents=1000,
        shipping_refund_cents=0,
        has_freight_insurance=True,
        return_shipping_payer="insurance",
        breakdown=(
            RefundBreakdownLine(kind="item_base", label="item", item_id="i1", amount_cents=1000),
        ),
        quoted_at=now,
        expires_at=now + timedelta(minutes=30),
        quote_hash="abc123",
    )
    assert RefundQuote.model_validate_json(quote.model_dump_json()) == quote
    with pytest.raises(ValidationError):
        PriceQuote.model_validate(
            {
                "user_id": "buyer",
                "in_stock": True,
                "items": [
                    {
                        "sku_id": "s1",
                        "product_id": "p1",
                        "shop_id": "shop",
                        "product_name": "Item",
                        "category": "audio",
                        "qty": 1,
                        "unit_price_cents": 100.0,
                        "subtotal_cents": 100,
                    }
                ],
                "original_total_cents": 100,
                "discount_total_cents": 0,
                "final_payable_cents": 100,
                "price_snapshot_at": now,
            }
        )
    draft = CheckoutDraft(
        draft_id="d1",
        quote=PriceQuote(
            user_id="buyer",
            in_stock=True,
            items=(),
            original_total_cents=0,
            discount_total_cents=0,
            final_payable_cents=0,
            price_snapshot_at=now,
        ),
        notice="Confirm on checkout page.",
    )
    assert draft.requires_user_checkout_confirmation is True
    tool = ToolResult(ok=True, tool_name="search_products", risk_level="read", facts={"count": 1})
    assert tool.model_dump(mode="json")["risk_level"] == "read"
