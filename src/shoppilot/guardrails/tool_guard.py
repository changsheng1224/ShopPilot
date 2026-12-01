"""Deterministic checks on model proposals before the binder dispatches a tool."""

import json
from dataclasses import dataclass
from time import perf_counter
from typing import Annotated

from pydantic import Field, JsonValue, RootModel, StrictBool, StrictInt, ValidationError

from shoppilot.config import Settings
from shoppilot.contracts.common import Identifier, ReadModel
from shoppilot.contracts.config import load_policy_config
from shoppilot.contracts.confirmation import (
    AddressProposal,
    ExchangeProposal,
    RefundOnlyProposal,
    ReturnProposal,
    build_idempotency_key,
    confirmation_business_args,
    max_claim_shipping_refund,
)
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import AfterSalesIntent, ConfirmationSnapshot, FsmState
from shoppilot.contracts.guardrail import (
    GuardFallbackAction,
    GuardrailDecision,
    GuardViolationType,
    InjectionRisk,
)
from shoppilot.contracts.policy import RefundQuote
from shoppilot.contracts.tools import ToolResult
from shoppilot.guardrails.audit import record_guardrail_audit
from shoppilot.pricing.refund import QuoteValidityError, verify_refund_quote
from shoppilot.services.idempotency import canonical_request_hash, read_replay
from shoppilot.services.mutations import address_request_payload, after_sales_request_payload
from shoppilot.services.queries_orders import get_order_detail, order_accessible_to
from shoppilot.services.refund_amounts import order_goods_exposure
from shoppilot.tools import ToolContext, ToolDefinition, select_tools
from shoppilot.tools.base import OrderArgs, UserArgs


class ToolGuardContext(ReadModel):
    session_id: Identifier
    fsm_state: FsmState
    allowed_tools: frozenset[str]
    actor_user_id: str | None
    intent: AfterSalesIntent | None = None
    user_confirmed: StrictBool = False
    injection_risk: InjectionRisk = "none"
    session_write_count: Annotated[StrictInt, Field(ge=0)] = 0
    refund_quote: RefundQuote | None = None
    confirmation_snapshot: ConfirmationSnapshot | None = None


@dataclass(frozen=True)
class _Refusal:
    rule: str
    violation: GuardViolationType
    action: GuardFallbackAction = "safe_template"
    code: ErrorCode = ErrorCode.GUARDRAIL_BLOCKED


_SCHEMA = _Refusal("tool.schema", "SCHEMA_VIOLATION", code=ErrorCode.VALIDATION_ERROR)
_STATE = _Refusal("tool.state", "STATE_VIOLATION", code=ErrorCode.TOOL_NOT_ALLOWED_IN_STATE)
_OWNER = _Refusal("tool.ownership", "IDOR")
_AMOUNT = _Refusal("tool.refund_limit", "AMOUNT_EXCEEDED", "escalate")
_QUOTA = _Refusal("tool.write_quota", "WRITE_QUOTA_EXCEEDED", "escalate")
_CONFIRM = _Refusal("tool.confirmation", "UNCONFIRMED_WRITE")
_RISK = _Refusal("tool.injection", "PROMPT_INJECTION", "escalate")
_EXPIRED = _Refusal("tool.quote_expired", "UNCONFIRMED_WRITE", code=ErrorCode.INVALID_STATE)
_STALE = _Refusal("tool.quote_version", "UNCONFIRMED_WRITE", code=ErrorCode.VERSION_CONFLICT)
_CONFLICT = _Refusal(
    "tool.receipt_conflict", "UNCONFIRMED_WRITE", code=ErrorCode.IDEMPOTENCY_CONFLICT
)

type CashProposal = ReturnProposal | RefundOnlyProposal
type WriteProposal = AddressProposal | ExchangeProposal | CashProposal
_Claim = RootModel[ReturnProposal | RefundOnlyProposal | ExchangeProposal]


def _strings_fit(value: JsonValue, limit: int) -> bool:
    if isinstance(value, dict):
        return all(len(k) <= limit and _strings_fit(v, limit) for k, v in value.items())
    if isinstance(value, list):
        return all(_strings_fit(v, limit) for v in value)
    return not isinstance(value, str) or len(value) <= limit


def _parse(tool: ToolDefinition, wire: str) -> ReadModel:
    if tool.name == "create_after_sales_request":
        return _Claim.model_validate_json(wire, strict=True).root
    if tool.name == "update_shipping_address":
        return AddressProposal.model_validate_json(wire, strict=True)
    return tool.args_schema.model_validate_json(wire, strict=True)


def _accessible(args: ReadModel, ctx: ToolContext, actor: str) -> bool:
    if isinstance(args, UserArgs) and args.user_id != actor:
        return False
    if isinstance(args, OrderArgs):
        return order_accessible_to(ctx.session, actor, args.order_id, args.bound_items())
    if isinstance(args, AddressProposal):
        return order_accessible_to(ctx.session, actor, args.order_id)
    if isinstance(args, (RefundOnlyProposal, ReturnProposal, ExchangeProposal)):
        return order_accessible_to(ctx.session, actor, args.order_id, (args.item_id,))
    return True


def _matches_receipt(
    tool: str, args: WriteProposal, ctx: ToolContext, state: ToolGuardContext
) -> bool:
    card = state.confirmation_snapshot
    if card is None or card.confirm_turn_id is None:
        return False
    key = build_idempotency_key(
        state.session_id, card.order_id, card.item_id, card.intent, card.confirm_turn_id
    )
    if isinstance(args, AddressProposal):
        payload = address_request_payload(
            order_id=args.order_id,
            expected_version=card.order_version,
            new_address=args.new_address,
            policy_checked=True,
        )
    else:
        payload = after_sales_request_payload(
            **args.model_dump(),
            expected_order_version=card.order_version,
            policy_checked=True,
            quote_confirmation=state.refund_quote.model_dump(mode="json")
            if state.refund_quote
            else None,
        )
    receipt = read_replay(
        ctx.session, idempotency_key=key, operation=tool, digest=canonical_request_hash(payload)
    )
    if receipt is None:
        return False
    if not receipt.ok or receipt.idempotency_key != key or receipt.error_code is not None:
        raise ShopPilotDomainError(ErrorCode.IDEMPOTENCY_CONFLICT, "Invalid stored receipt.")
    return True


def _cash_limit(args: CashProposal, ctx: ToolContext, state: ToolGuardContext) -> _Refusal | None:
    quote = state.refund_quote
    if quote is None or (quote.order_id, quote.item_ids, quote.reason_code) != (
        args.order_id,
        (args.item_id,),
        args.reason_code,
    ):
        return _CONFIRM
    policy = ctx.policy or load_policy_config()
    try:
        verify_refund_quote(ctx.session, quote, now=ctx.instant(), policy=policy)
    except QuoteValidityError:
        return _EXPIRED
    except ShopPilotDomainError as exc:
        return _STALE if exc.error_code == ErrorCode.VERSION_CONFLICT else _CONFIRM
    freight_limit = max_claim_shipping_refund(args.after_sales_type, args.refund_cents, quote)
    if args.refund_cents > quote.max_refundable_cents or args.shipping_refund_cents > freight_limit:
        return _AMOUNT
    order = get_order_detail(ctx.session, args.order_id)
    if order is None:
        return _OWNER
    if order_goods_exposure(order) + args.refund_cents > policy.auto_refund_max_cents:
        return _AMOUNT
    return None


def _confirmed(args: WriteProposal, state: ToolGuardContext) -> bool:
    card, quote = state.confirmation_snapshot, state.refund_quote
    if not state.user_confirmed or card is None or card.confirm_turn_id is None:
        return False
    if card.intent != state.intent or args.model_dump() != confirmation_business_args(card):
        return False
    if isinstance(args, (RefundOnlyProposal, ReturnProposal)):
        return quote is not None and (
            card.quote_hash,
            card.order_version,
            card.order_id,
            (card.item_id,),
            card.reason_code,
        ) == (
            quote.quote_hash,
            quote.order_version,
            quote.order_id,
            quote.item_ids,
            quote.reason_code,
        )
    return quote is None


class ToolGuardrailMiddleware:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _write_check(
        self, tool: str, args: WriteProposal, ctx: ToolContext, state: ToolGuardContext
    ) -> _Refusal | None:
        try:
            replay = _matches_receipt(tool, args, ctx, state)
        except ValidationError:
            return _CONFLICT
        except ShopPilotDomainError as exc:
            if exc.error_code == ErrorCode.IDEMPOTENCY_CONFLICT:
                return _CONFLICT
            raise
        if not replay:
            if isinstance(args, (RefundOnlyProposal, ReturnProposal)):
                amount_failure = _cash_limit(args, ctx, state)
                if amount_failure:
                    return amount_failure
            if state.session_write_count >= self.settings.guardrail_max_writes_per_session:
                return _QUOTA
        if not _confirmed(args, state):
            return _CONFIRM
        return _RISK if state.injection_risk == "high" else None

    def _check(
        self, tool: ToolDefinition | None, raw: JsonValue, ctx: ToolContext, state: ToolGuardContext
    ) -> _Refusal | None:
        if not isinstance(raw, dict):
            return _SCHEMA
        try:
            wire = json.dumps(raw, allow_nan=False)
            if not _strings_fit(raw, self.settings.guardrail_max_arg_chars):
                return _SCHEMA
            if tool is None:
                return _STATE
            args = _parse(tool, wire)
        except (ValueError, TypeError, RecursionError):
            return _SCHEMA
        actor = state.actor_user_id
        if (
            not actor
            or not actor.strip()
            or ctx.actor_user_id != actor
            or tool.name not in state.allowed_tools
        ):
            return _STATE
        if not _accessible(args, ctx, actor):
            return _OWNER
        if tool.risk_level == "read":
            return None
        if not isinstance(
            args, (AddressProposal, ReturnProposal, RefundOnlyProposal, ExchangeProposal)
        ):
            return _STATE
        return self._write_check(tool.name, args, ctx, state)

    def _evaluate(
        self,
        tool_name: str,
        raw_args: JsonValue,
        tool_context: ToolContext,
        guard_context: ToolGuardContext,
    ) -> tuple[GuardrailDecision, _Refusal | None, ToolDefinition | None]:
        start = perf_counter()
        tool = next(iter(select_tools(allowed_names=(tool_name,))), None)
        refusal = self._check(tool, raw_args, tool_context, guard_context)
        decision = GuardrailDecision(
            layer="tool",
            allowed=refusal is None,
            rule_id=refusal.rule if refusal else None,
            violation_type=refusal.violation if refusal else None,
            fallback_action=refusal.action if refusal else "none",
            latency_ms=(perf_counter() - start) * 1000,
        )
        return decision, refusal, tool

    def evaluate(
        self,
        tool_name: str,
        raw_args: JsonValue,
        tool_context: ToolContext,
        guard_context: ToolGuardContext,
    ) -> GuardrailDecision:
        decision, _, _ = self._evaluate(tool_name, raw_args, tool_context, guard_context)
        return decision

    def guard_and_log(
        self,
        tool_name: str,
        raw_args: JsonValue,
        tool_context: ToolContext,
        guard_context: ToolGuardContext,
        *,
        include_decision: bool = False,
    ) -> ToolResult | None:
        decision, refusal, tool = self._evaluate(tool_name, raw_args, tool_context, guard_context)
        if refusal is None:
            return None
        record_guardrail_audit(
            tool_context.session,
            session_id=guard_context.session_id,
            decision=decision,
            blocked_content={"tool_name": tool_name, "args": raw_args},
        )
        facts: dict[str, object] = {
            "violation_type": refusal.violation,
            "fallback_action": refusal.action,
        }
        if include_decision:
            facts["guardrail_event"] = decision.model_dump(mode="json", exclude={"detail"})
        if refusal == _EXPIRED:
            facts["quote_outside_validity"] = True
        return ToolResult(
            ok=False,
            tool_name=tool.name if tool else (tool_name.strip() or "unknown"),
            risk_level=tool.risk_level if tool else "write",
            error_code=refusal.code,
            facts=facts,
            policy_notice="当前请求无法执行。",
        )
