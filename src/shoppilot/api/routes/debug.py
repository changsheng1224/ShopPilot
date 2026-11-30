from typing import Annotated, Self

from fastapi import APIRouter, Depends, Query, Request
from pydantic import Field, model_validator
from sqlalchemy.orm import Session

from shoppilot.config import Settings, require_resettable_env
from shoppilot.contracts.common import ApiErrorResponse, ReadModel
from shoppilot.contracts.dto import OrderDetailDTO, OrderStatus, OrderSummaryDTO, ProductDTO
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.db.seeder import BuiltinSeed, SeedLoadResult, builtin_seed_path, reset_and_load_seed
from shoppilot.db.session import get_db_session
from shoppilot.db.snapshot import Snapshot, export_db_snapshot
from shoppilot.services.queries_catalog import search_products
from shoppilot.services.queries_orders import get_order_detail, list_user_orders

router = APIRouter(prefix="/api/debug", responses={422: {"model": ApiErrorResponse}})
DbSession = Annotated[Session, Depends(get_db_session)]


class ProductFilters(ReadModel):
    query: str | None = None
    category: str | None = None
    shop_id: str | None = None
    min_price_cents: int | None = Field(default=None, ge=0)
    max_price_cents: int | None = Field(default=None, ge=0)
    limit: int = Field(default=20, ge=0)

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if (
            self.min_price_cents is not None
            and self.max_price_cents is not None
            and self.min_price_cents > self.max_price_cents
        ):
            raise ValueError("Minimum price exceeds maximum price.")
        return self


class ResetSeedRequest(ReadModel):
    seed_file: BuiltinSeed


def resettable_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    require_resettable_env(settings)
    return settings


@router.get("/products")
def products(
    session: DbSession, filters: Annotated[ProductFilters, Query()]
) -> tuple[ProductDTO, ...]:
    return search_products(
        session,
        query=filters.query,
        category=filters.category,
        shop_id=filters.shop_id,
        min_price_cents=filters.min_price_cents,
        max_price_cents=filters.max_price_cents,
        limit=filters.limit,
    )


@router.get("/users/{user_id}/orders", responses={404: {"model": ApiErrorResponse}})
def user_orders(
    user_id: str,
    session: DbSession,
    status: OrderStatus | None = None,
    limit: Annotated[int, Query(ge=0)] = 20,
) -> tuple[OrderSummaryDTO, ...]:
    orders = list_user_orders(session, user_id, status=status, limit=limit)
    if orders is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "User not found.")
    return orders


@router.get("/orders/{order_id}", responses={404: {"model": ApiErrorResponse}})
def order_detail(order_id: str, session: DbSession) -> OrderDetailDTO:
    order = get_order_detail(session, order_id)
    if order is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Order not found.")
    return order


@router.get("/snapshot")
def snapshot(session: DbSession) -> Snapshot:
    return export_db_snapshot(session)


@router.post("/reset-seed", responses={403: {"model": ApiErrorResponse}})
def reset_seed(
    seed: ResetSeedRequest,
    request: Request,
    settings: Annotated[Settings, Depends(resettable_settings)],
    session: DbSession,
) -> SeedLoadResult:
    result = reset_and_load_seed(session, builtin_seed_path(seed.seed_file), settings)
    request.app.state.scenario_now = result.anchor_time
    return result
