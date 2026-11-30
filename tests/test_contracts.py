import pytest
from pydantic import ValidationError

from shoppilot.contracts.common import ApiErrorResponse, MutationResult
from shoppilot.contracts.dto import ProductDTO, SkuDTO
from shoppilot.contracts.errors import ErrorCode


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
