"""Deterministic checks on model proposals before the binder dispatches a tool."""

import json
from dataclasses import dataclass
from time import perf_counter
from typing import Annotated, Self

from pydantic import Field, JsonValue, RootModel, StrictBool, StrictInt, ValidationError

from shoppilot.config import Settings
from shoppilot.contracts.common import Identifier, MutationResult, ReadModel
from shoppilot.contracts.config import load_policy_config
from shoppilot.contracts.confirmation import (
    AddressProposal,
    CancelConfirmationSnapshot,
    ExchangeProposal,
    RefundOnlyProposal,
    ReturnProposal,
    TicketRegistration,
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
from shoppilot.contracts.multi_agent import SubtaskSlot
from shoppilot.contracts.policy import RefundQuote
from shoppilot.contracts.task_stack import EntityBinding
from shoppilot.contracts.tool_scope import domain_tool_names
from shoppilot.contracts.tools import ToolResult
from shoppilot.db.models import SupportSession
from shoppilot.guardrails.audit import record_guardrail_audit
from shoppilot.llm import ToolCallProposal
from shoppilot.pricing.refund import QuoteValidityError, verify_refund_quote
from shoppilot.services.idempotency import canonical_request_hash, read_replay
from shoppilot.services.mutations import address_request_payload, after_sales_request_payload
from shoppilot.services.queries_orders import get_order_detail, order_accessible_to
from shoppilot.services.refund_amounts import order_goods_exposure
from shoppilot.tools import ToolContext, ToolDefinition, select_tools
from shoppilot.tools.base import OrderArgs, UserArgs
from shoppilot.tools.write_tools import CancelProposal, RegistrationProposal

_CHECKPOINT_FIELDS = {
    "fsm_state",
    "intent",
    "user_confirmed",
    "confirmation_snapshot",
    "refund_quote",
    "cancel_confirmation",
    "registration",
    "active_binding",
    "pending_disambiguation",
}


class ToolGuardContext(ReadModel):
    session_id: Identifier
    fsm_state: FsmState
    allowed_tools: frozenset[str]
    slot: SubtaskSlot | None = None
    cancel_confirmation: CancelConfirmationSnapshot | None = None
    registration: TicketRegistration | None = None
    actor_user_id: str | None
    intent: AfterSalesIntent | None = None
    user_confirmed: StrictBool = False
    injection_risk: InjectionRisk = "none"
    session_write_count: Annotated[StrictInt, Field(ge=0)] = 0
    refund_quote: RefundQuote | None = None
    confirmation_snapshot: ConfirmationSnapshot | None = None
    active_binding: EntityBinding | None = None
    pending_disambiguation: StrictBool = False

    def framed(self) -> Self:
        """Restore a task-frame binding saved on the slot before a prepare or commit."""
        slot = self.slot
        if slot is None:
            return self
        saved = slot.domain_state
        updates: dict[str, object] = {}
        if self.active_binding is None and "active_binding" in saved:
            updates["active_binding"] = EntityBinding.model_validate(saved["active_binding"])
        if not self.pending_disambiguation and saved.get("pending_disambiguation") is True:
            updates["pending_disambiguation"] = True
        return self.model_copy(update=updates) if updates else self

    def pending_slot(self, proposal: dict[str, JsonValue]) -> SubtaskSlot:
        assert self.slot is not None
        include = set(_CHECKPOINT_FIELDS)
        if self.active_binding is None:
            include.remove("active_binding")
        if not self.pending_disambiguation:
            include.remove("pending_disambiguation")
        facts = self.model_dump(mode="json", include=include)
        return self.slot.model_copy(
            update={
                "domain_state": {**self.slot.domain_state, **facts, "pending_proposal": proposal}
            }
        )

    @classmethod
    def from_slot(
        cls,
        slot: SubtaskSlot,
        *,
        session_id: str,
        actor_user_id: str,
        allowed_tools: frozenset[str],
        session_write_count: int,
        injection_risk: InjectionRisk,
    ) -> Self:
        # Permissions, caller identity and global counters come from the current parent session.
        saved = {k: v for k, v in slot.domain_state.items() if k in _CHECKPOINT_FIELDS}
        return cls.model_validate_json(
            json.dumps(
                {
                    **saved,
                    "slot": slot.model_dump(mode="json"),
                    "session_id": session_id,
                    "actor_user_id": actor_user_id,
                    "allowed_tools": sorted(allowed_tools),
                    "session_write_count": session_write_count,
                    "injection_risk": injection_risk,
                }
            ),
            strict=True,
        )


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
_BINDING = _Refusal(
    "tool.entity_binding", "ENTITY_BINDING_MISMATCH", code=ErrorCode.ENTITY_BINDING_MISMATCH
)
_OWNERSHIP = _Refusal(
    "tool.ownership_lock", "OWNERSHIP_LOCKED", code=ErrorCode.OWNERSHIP_LOCKED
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


def _parse(tool: ToolDefinition, wire: str, scoped: bool) -> ReadModel:
    if scoped and tool.name == "cancel_order":
        return CancelProposal.model_validate_json(wire, strict=True)
    if scoped and tool.name in ("escalate_to_human_ticket", "register_expedite_shipment"):
        return RegistrationProposal.model_validate_json(wire, strict=True)
    if tool.name == "create_after_sales_request":
        return _Claim.model_validate_json(wire, strict=True).root
    if tool.name == "update_shipping_address":
        return AddressProposal.model_validate_json(wire, strict=True)
    return tool.args_schema.model_validate_json(wire, strict=True)


def _frame_armed(state: ToolGuardContext) -> bool:
    # V05 slots carry no entity binding. Arm only for a real task frame: an explicit
    # binding or an open disambiguation card, including values restored from its checkpoint.
    return state.pending_disambiguation or state.active_binding is not None


def _binding_lock(tool: str, args: ReadModel, state: ToolGuardContext) -> _Refusal | None:
    if not _frame_armed(state):
        return None
    binding = state.active_binding
    order_id = getattr(args, "order_id", None)
    item_id = getattr(args, "item_id", None)
    mismatched_item = tool == "create_after_sales_request" and (
        binding is None or binding.item_id is None or item_id != binding.item_id
    )
    if (
        state.pending_disambiguation
        or binding is None
        or binding.order_id is None
        or order_id != binding.order_id
        or mismatched_item
    ):
        return _BINDING
    return None


def _write_locks(
    tool: str, args: ReadModel, ctx: ToolContext, state: ToolGuardContext
) -> _Refusal | None:
    locked = _binding_lock(tool, args, state)
    if locked is not None:
        return locked
    # A missing session row is still an AI turn. Only a recorded non-AI owner blocks writes.
    row = ctx.session.get(SupportSession, state.session_id)
    if row is not None and row.ownership_state != "AI_ACTIVE":
        return _OWNERSHIP
    return None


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


@dataclass(frozen=True)
class ScopedOperation:
    key: str
    operation: str
    payload: dict[str, object]
    wire: dict[str, object]

    def stored_receipt(self, ctx: ToolContext) -> MutationResult | None:
        receipt = read_replay(
            ctx.session,
            idempotency_key=self.key,
            operation=self.operation,
            digest=canonical_request_hash(self.payload),
        )
        if receipt is not None and (
            not receipt.ok or receipt.idempotency_key != self.key or receipt.error_code is not None
        ):
            raise ShopPilotDomainError(ErrorCode.IDEMPOTENCY_CONFLICT, "Invalid stored receipt.")
        return receipt


def _after_sales_operation(
    tool: str, args: WriteProposal, state: ToolGuardContext
) -> ScopedOperation | None:
    card = state.confirmation_snapshot
    if card is None or card.confirm_turn_id is None:
        return None
    key = build_idempotency_key(
        state.session_id, card.order_id, card.item_id, card.intent, card.confirm_turn_id
    )
    wire = args.model_dump(mode="json")
    if isinstance(args, AddressProposal):
        wire["expected_version"] = card.order_version
        payload = address_request_payload(
            order_id=args.order_id,
            expected_version=card.order_version,
            new_address=args.new_address,
            policy_checked=True,
        )
    else:
        wire["expected_order_version"] = card.order_version
        if state.refund_quote:
            wire["quote"] = state.refund_quote.model_dump(mode="json")
        payload = after_sales_request_payload(
            **args.model_dump(),
            expected_order_version=card.order_version,
            policy_checked=True,
            quote_confirmation=state.refund_quote.model_dump(mode="json")
            if state.refund_quote
            else None,
        )
    return ScopedOperation(key, tool, payload, {**wire, "idempotency_key": key})


def _registration_or_cancel(
    tool: str, args: CancelProposal | RegistrationProposal, state: ToolGuardContext
) -> ScopedOperation | None:
    """Resolve one authorized write from the server slot, never from model-supplied controls."""
    slot = state.slot
    if slot is None or slot.order_id != args.order_id:
        return None
    identity = (state.session_id, slot.subtask_id, args.order_id)
    turn: int | None = None
    wire = args.model_dump(mode="json")
    if isinstance(args, CancelProposal):
        card = state.cancel_confirmation
        if (
            tool != "cancel_order"
            or slot.domain != "order"
            or not state.user_confirmed
            or card is None
            or card.confirm_turn_id is None
            or (card.session_id, card.subtask_id, card.order_id) != identity
            or (card.reason, card.order_version) != (args.reason, slot.order_version)
        ):
            return None
        turn = card.confirm_turn_id
        wire["expected_version"] = card.order_version
        operation, payload = tool, dict(wire)
    else:
        ticket = state.registration
        if ticket is None or (ticket.session_id, ticket.subtask_id, ticket.order_id) != identity:
            return None
        expedite = ticket.basis == "buyer_expedite"
        if (
            slot.domain != ("order" if expedite else "dispute")
            or tool != ("register_expedite_shipment" if expedite else "escalate_to_human_ticket")
            or (args.user_id, args.summary, args.evidence_refs)
            != (ticket.user_id, ticket.summary, ticket.evidence_refs)
        ):
            return None
        payload = {**wire, "category": ticket.category}
        if not expedite:
            wire["category"] = ticket.category
        operation = "create_dispute_ticket"
    key = canonical_request_hash({"scope": identity, "tool": tool, "confirmation": turn})
    return ScopedOperation(key, operation, payload, {**wire, "idempotency_key": key})


def operation_for_call(call: ToolCallProposal, state: ToolGuardContext) -> ScopedOperation | None:
    definitions = select_tools(allowed_names=(call.name,))
    if not definitions or definitions[0].risk_level != "write":
        return None
    args = _parse(definitions[0], json.dumps(call.args), state.slot is not None)
    if isinstance(args, (CancelProposal, RegistrationProposal)):
        return _registration_or_cancel(call.name, args, state)
    if isinstance(args, (AddressProposal, ReturnProposal, RefundOnlyProposal, ExchangeProposal)):
        if _confirmed(args, state):
            return _after_sales_operation(call.name, args, state)
    return None


class ToolGuardrailMiddleware:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _write_check(
        self, tool: str, args: WriteProposal, ctx: ToolContext, state: ToolGuardContext
    ) -> _Refusal | None:
        try:
            operation = _after_sales_operation(tool, args, state)
            replay = operation.stored_receipt(ctx) if operation else None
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

    def _scoped_check(
        self,
        tool: str,
        args: CancelProposal | RegistrationProposal,
        ctx: ToolContext,
        state: ToolGuardContext,
    ) -> _Refusal | None:
        op = _registration_or_cancel(tool, args, state)
        if op is None:
            return _CONFIRM
        if state.injection_risk == "high":
            return _RISK
        try:
            receipt = op.stored_receipt(ctx)
        except ValidationError:
            return _CONFLICT
        except ShopPilotDomainError as exc:
            if exc.error_code == ErrorCode.IDEMPOTENCY_CONFLICT:
                return _CONFLICT
            raise
        if receipt is not None:
            return None
        if state.session_write_count >= self.settings.guardrail_max_writes_per_session:
            return _QUOTA
        return None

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
            if state.slot is not None and (
                state.slot.status not in ("active", "awaiting_user")
                or tool.name not in state.allowed_tools
                or tool.name
                not in domain_tool_names(state.slot.domain, state.fsm_state, state.intent)
            ):
                return _STATE
            args = _parse(tool, wire, state.slot is not None)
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
        # After ownership is known and before quota or confirmation can authorize the write.
        locked = _write_locks(tool.name, args, ctx, state)
        if locked is not None:
            return locked
        if state.slot is not None and isinstance(args, (CancelProposal, RegistrationProposal)):
            return self._scoped_check(tool.name, args, ctx, state)
        if not isinstance(
            args, (AddressProposal, ReturnProposal, RefundOnlyProposal, ExchangeProposal)
        ):
            return _STATE
        if state.slot is not None:
            card = state.confirmation_snapshot
            if card is None or (state.slot.order_id, state.slot.order_version) != (
                args.order_id,
                card.order_version,
            ):
                return _CONFIRM
            if not isinstance(args, AddressProposal) and state.slot.item_id != args.item_id:
                return _CONFIRM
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
