from datetime import UTC, datetime
from itertools import groupby
from operator import attrgetter

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from shoppilot.contracts.dto import ProductDTO, SkuDetailDTO, SkuDTO, UserCouponDTO
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.db.models import Coupon, Product, Sku, User, UserCoupon
from shoppilot.services._query_support import check_nonnegative, exists_by_id, read_views


def shop_exists(session: Session, shop_id: str) -> bool:
    return exists_by_id(session, Product.shop_id, shop_id)


def search_products(
    session: Session,
    *,
    query: str | None = None,
    category: str | None = None,
    shop_id: str | None = None,
    min_price_cents: int | None = None,
    max_price_cents: int | None = None,
    limit: int = 20,
) -> tuple[ProductDTO, ...]:
    check_nonnegative(limit, "limit")
    products = select(
        Product.product_id,
        Product.shop_id,
        Product.name,
        Product.category,
        Product.return_policy_tag,
    )
    if query:
        products = products.where(Product.name.icontains(query, autoescape=True))
    if category is not None:
        products = products.where(Product.category == category)
    if shop_id is not None:
        products = products.where(Product.shop_id == shop_id)

    if min_price_cents is not None or max_price_cents is not None:
        matching = select(Sku.sku_id).where(Sku.product_id == Product.product_id)
        if min_price_cents is not None:
            check_nonnegative(min_price_cents, "min_price_cents")
            matching = matching.where(Sku.price_cents >= min_price_cents)
        if max_price_cents is not None:
            check_nonnegative(max_price_cents, "max_price_cents")
            matching = matching.where(Sku.price_cents <= max_price_cents)
        if (
            min_price_cents is not None
            and max_price_cents is not None
            and min_price_cents > max_price_cents
        ):
            raise ShopPilotDomainError(
                ErrorCode.VALIDATION_ERROR, "Minimum price exceeds maximum price."
            )
        products = products.where(matching.exists())

    # Limit products before joining variants so a page never cuts off a product's SKU list.
    page = products.order_by(Product.product_id).limit(limit).subquery()
    rows = session.connection().execute(
        select(
            page,
            Sku.sku_id,
            Sku.specs,
            Sku.dispatch_within_hours,
            Sku.price_cents,
            Sku.available_stock,
            Sku.frozen_stock,
        )
        .outerjoin(Sku, Sku.product_id == page.c.product_id)
        .order_by(page.c.product_id, Sku.sku_id)
    )
    results = []
    for _, group in groupby(rows, key=attrgetter("product_id")):
        variants = list(group)
        header = variants[0]
        results.append(
            ProductDTO(
                product_id=header.product_id,
                shop_id=header.shop_id,
                name=header.name,
                category=header.category,
                return_policy_tag=header.return_policy_tag,
                skus=tuple(
                    SkuDTO.model_validate(row) for row in variants if row.sku_id is not None
                ),
            )
        )
    return tuple(results)


def get_product(session: Session, product_id: str) -> ProductDTO | None:
    header = (
        session.connection()
        .execute(
            select(
                Product.product_id,
                Product.shop_id,
                Product.name,
                Product.category,
                Product.return_policy_tag,
            ).where(Product.product_id == product_id)
        )
        .one_or_none()
    )
    if header is None:
        return None
    skus = read_views(
        session,
        select(Sku.__table__).where(Sku.product_id == product_id).order_by(Sku.sku_id),
        SkuDTO,
    )
    return ProductDTO(
        product_id=header.product_id,
        shop_id=header.shop_id,
        name=header.name,
        category=header.category,
        return_policy_tag=header.return_policy_tag,
        skus=skus,
    )


def get_sku_detail(session: Session, sku_id: str) -> SkuDetailDTO | None:
    product = (
        session.connection()
        .execute(
            select(
                Product.product_id,
                Product.shop_id,
                Product.name,
                Product.category,
                Product.return_policy_tag,
            )
            .join(Sku, Sku.product_id == Product.product_id)
            .where(Sku.sku_id == sku_id)
        )
        .one_or_none()
    )
    if product is None:
        return None
    variants = read_views(
        session,
        select(Sku.__table__)
        .where(
            Sku.product_id == product.product_id,
            or_(Sku.sku_id == sku_id, Sku.available_stock > 0),
        )
        .order_by(Sku.sku_id),
        SkuDTO,
    )
    for sku in variants:
        if sku.sku_id == sku_id:
            return SkuDetailDTO(
                **sku.model_dump(),
                shop_id=product.shop_id,
                product_name=product.name,
                category=product.category,
                return_policy_tag=product.return_policy_tag,
                alternatives=tuple(v for v in variants if v.sku_id != sku_id),
            )
    return None


def list_user_coupons(
    session: Session,
    user_id: str,
    *,
    only_available: bool = True,
    now: datetime | None = None,
) -> tuple[UserCouponDTO, ...] | None:
    if not exists_by_id(session, User.user_id, user_id):
        return None
    coupons = (
        select(Coupon.__table__, UserCoupon.user_coupon_id, UserCoupon.is_redeemed)
        .join(UserCoupon, UserCoupon.coupon_id == Coupon.coupon_id)
        .where(UserCoupon.user_id == user_id)
    )
    if only_available:
        instant = now if now is not None else datetime.now(UTC)
        coupons = coupons.where(
            UserCoupon.is_redeemed.is_(False),
            Coupon.valid_from <= instant,
            Coupon.valid_until > instant,
        )
    return read_views(session, coupons.order_by(UserCoupon.user_coupon_id), UserCouponDTO)
