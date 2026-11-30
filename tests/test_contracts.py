from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from pydantic import ValidationError

from shoppilot.contracts.common import ApiErrorResponse, MutationResult
from shoppilot.contracts.dto import CouponDTO, ProductDTO, SkuDTO
from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.fsm import (
    ChatRequest,
    ChatResponse,
    ConfirmationDecision,
    ConfirmationSnapshot,
)
from shoppilot.contracts.policy import EligibilityResult, RefundBreakdownLine, RefundQuote
from shoppilot.contracts.pricing import CheckoutDraft, PriceQuote
from shoppilot.contracts.tools import ToolResult


def test_confirmation_survives_checkpoint_round_trip() -> None:
    card = ConfirmationSnapshot.model_validate(
        {
            "intent": "REFUND_ONLY",
            "order_id": "o-1",
            "order_version": 4,
            "item_id": "i-1",
            "reason_code": "DAMAGED",
            "reason": "破损",
            "quote_hash": "quote-digest",
            "refund_cents": 0,
            "shipping_refund_cents": 600,
        }
    )
    confirmed = ConfirmationSnapshot.model_validate({**card.model_dump(), "confirm_turn_id": 2})
    restored = ConfirmationSnapshot.model_validate_json(confirmed.model_dump_json())
    assert card.confirm_turn_id is None
    assert (
        restored.confirm_turn_id,
        restored.order_version,
        restored.refund_cents,
        restored.shipping_refund_cents,
        restored.quote_hash,
    ) == (2, 4, 0, 600, "quote-digest")


@pytest.mark.parametrize(
    "field,value",
    [
        ("refund_cents", True),
        ("shipping_refund_cents", 1.5),
        ("refund_cents", -1),
        ("order_version", 0),
        ("confirm_turn_id", "2"),
        ("target_sku_id", "other"),
        ("quote_hash", None),
        ("model_instruction", "replace amount"),
    ],
)
def test_invalid_confirmation_card_cannot_be_persisted(field: str, value: object) -> None:
    card = {
        "intent": "RETURN_REFUND",
        "order_id": "o",
        "order_version": 1,
        "item_id": "i",
        "reason": "损坏",
        "reason_code": "DAMAGED",
        "quote_hash": "digest",
        "refund_cents": 99,
    }
    with pytest.raises(ValidationError):
        ConfirmationSnapshot.model_validate({**card, field: value})


def test_confirmation_cannot_authorize_a_modified_amount() -> None:
    change = {"refund_cents": 0}
    revised = ConfirmationDecision.model_validate({"action": "modify", "changes": change})
    assert revised.changes and revised.changes.refund_cents == 0
    with pytest.raises(ValidationError):
        ConfirmationDecision.model_validate({"action": "confirm", "changes": change})
    with pytest.raises(ValidationError):
        ConfirmationDecision.model_validate({"action": "modify", "changes": {}})


def test_chat_io_rejects_client_control_and_unknown_state() -> None:
    with pytest.raises(ValidationError):
        ChatRequest.model_validate(
            {
                "user_id": "buyer",
                "session_id": "chat",
                "message": "确认",
                "user_confirmed": True,
            }
        )
    with pytest.raises(ValidationError) as invalid:
        ChatResponse.model_validate(
            {
                "session_id": "chat",
                "reply": "确认",
                "fsm_state": "APPROVED",
                "allowed_tools": [],
            }
        )
    assert ("fsm_state",) in {error["loc"] for error in invalid.value.errors()}


def test_turn_trace_distinguishes_no_call_from_a_blocked_call() -> None:
    response = ChatResponse.model_validate(
        {
            "session_id": "s",
            "fsm_state": "IDENTIFY_ORDER",
            "reply": "请选择订单。",
            "allowed_tools": ["list_user_orders"],
            "trace": {
                "turn_index": 1,
                "start_state": "INIT",
                "end_state": "IDENTIFY_ORDER",
                "nodes": [
                    {"fsm_state": "INIT", "allowed_tools": []},
                    {
                        "fsm_state": "IDENTIFY_ORDER",
                        "allowed_tools": ["list_user_orders"],
                        "calls": [
                            {
                                "args": {"order_id": "o"},
                                "result": {
                                    "ok": False,
                                    "tool_name": "cancel_order",
                                    "risk_level": "write",
                                    "error_code": "TOOL_NOT_ALLOWED_IN_STATE",
                                },
                            }
                        ],
                    },
                ],
            },
        }
    )
    restored = ChatResponse.model_validate_json(response.model_dump_json())
    assert restored.trace is not None
    initial, lookup = restored.trace.nodes
    assert initial.allowed_tools == () and initial.calls == ()
    (blocked,) = lookup.calls
    assert blocked.result.tool_name not in lookup.allowed_tools
    assert (blocked.result.ok, blocked.result.error_code) == (
        False,
        ErrorCode.TOOL_NOT_ALLOWED_IN_STATE,
    )


@pytest.mark.parametrize(
    "intent,fields,invalid",
    [
        (
            "EXCHANGE",
            {
                "item_id": "i",
                "target_sku_id": "white",
                "reason_code": "WRONG_ITEM",
                "reason": "发错规格",
            },
            {"refund_cents": 1},
        ),
        ("CHANGE_ADDRESS", {"new_address": "演练新址"}, {"item_id": "i"}),
    ],
)
def test_non_cash_snapshot_excludes_unrelated_claims(
    intent: str, fields: dict[str, object], invalid: dict[str, object]
) -> None:
    card = ConfirmationSnapshot.model_validate(
        {"intent": intent, "order_id": "o", "order_version": 2, **fields}
    )
    assert card.quote_hash is None and card.refund_cents == card.shipping_refund_cents == 0
    with pytest.raises(ValidationError):
        ConfirmationSnapshot.model_validate({**card.model_dump(), **invalid})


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
