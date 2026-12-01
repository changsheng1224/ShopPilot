"""Typed agent tool definitions and their shared invocation boundary."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic import ValidationError
from sqlalchemy.orm import Session

from shoppilot.contracts.common import Identifier, ReadModel
from shoppilot.contracts.config import PolicyConfig
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.policy import EligibilityResult
from shoppilot.contracts.tools import ToolResult, ToolRiskLevel
from shoppilot.pricing.checkout import InsufficientStockError
from shoppilot.pricing.refund import QuoteValidityError
from shoppilot.services.queries_orders import order_accessible_to


@dataclass(frozen=True)
class ToolContext:
    session: Session
    now: datetime | None = None
    policy: PolicyConfig | None = None
    actor_user_id: str | None = None
    support_session_id: str | None = None

    def instant(self) -> datetime:
        return self.now if self.now is not None else datetime.now(UTC)


class UserArgs(ReadModel):
    user_id: Identifier


class OrderArgs(ReadModel):
    order_id: Identifier

    def bound_items(self) -> tuple[str, ...]:
        return ()


class PolicyRefusal(ShopPilotDomainError):
    def __init__(self, decision: EligibilityResult) -> None:
        super().__init__(ErrorCode.INVALID_STATE, decision.explanation)
        self.decision = decision


def _authorize(context: ToolContext, args: ReadModel) -> None:
    actor = context.actor_user_id
    if actor is None:
        return
    if isinstance(args, UserArgs) and actor != args.user_id:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到可访问的业务记录。")
    if isinstance(args, OrderArgs) and not order_accessible_to(
        context.session, actor, args.order_id, args.bound_items()
    ):
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到可访问的业务记录。")


type Output = tuple[dict[str, object], str | None]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    risk_level: ToolRiskLevel
    description: str
    args_schema: type[ReadModel]
    handler: Callable[[ToolContext, object], ToolResult]


def define_tool[A: ReadModel](
    name: str,
    risk: ToolRiskLevel,
    description: str,
    schema: type[A],
    execute: Callable[[ToolContext, A], Output],
) -> ToolDefinition:
    def invoke(context: ToolContext, raw_args: object) -> ToolResult:
        error_facts: dict[str, object] = {}
        try:
            # Strict JSON accepts ISO timestamps and arrays, but never coerces scalar types.
            try:
                wire = json.dumps(raw_args, allow_nan=False)
            except (ValueError, TypeError) as exc:
                raise ShopPilotDomainError(
                    ErrorCode.VALIDATION_ERROR, "工具参数必须是 JSON 对象。"
                ) from exc
            args = schema.model_validate_json(wire, strict=True)
            _authorize(context, args)
            facts, notice = execute(context, args)
            return ToolResult(
                ok=True, tool_name=name, risk_level=risk, facts=facts, policy_notice=notice
            )
        except ValidationError as exc:
            fields = ", ".join(
                ".".join(map(str, e["loc"])) for e in exc.errors(include_input=False)
            )
            code, notice = ErrorCode.VALIDATION_ERROR, f"工具参数无效（{fields or name}）。"
        except ShopPilotDomainError as exc:
            code, notice = exc.error_code, exc.message
            if isinstance(exc, PolicyRefusal):
                error_facts = exc.decision.model_dump(mode="json")
            elif isinstance(exc, QuoteValidityError):
                error_facts["quote_outside_validity"] = True
            elif isinstance(exc, InsufficientStockError):
                notice = "库存不足，无法生成配单草稿；可查看同商品的有货规格。"
                error_facts["out_of_stock_items"] = [
                    item.model_dump(mode="json") for item in exc.out_of_stock_items
                ]
        return ToolResult(
            ok=False,
            tool_name=name,
            risk_level=risk,
            facts=error_facts,
            error_code=code,
            policy_notice=notice,
        )

    return ToolDefinition(name, risk, description, schema, invoke)
