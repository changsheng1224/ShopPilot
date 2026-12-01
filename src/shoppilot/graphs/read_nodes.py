"""Read-node transitions driven by authenticated commerce-tool results."""

from pydantic import ValidationError

from shoppilot.contracts.confirmation import max_claim_shipping_refund
from shoppilot.contracts.dto import OrderDetailDTO
from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.fsm import ConfirmationChanges
from shoppilot.contracts.policy import EligibilityResult, RefundQuote
from shoppilot.contracts.tools import ToolResult
from shoppilot.graphs.guards import (
    GuardState,
    can_enter_check_eligibility,
    prepare_confirmation_snapshot,
    reset_stale_confirmation_state,
)
from shoppilot.graphs.state import AfterSalesState, Visit
from shoppilot.llm import ToolCallProposal


def apply_changes(state: AfterSalesState, changes: ConfirmationChanges) -> None:
    if not changes.model_dump(exclude_none=True):
        return
    state["refund_cents"] = state.get("requested_goods")
    state["shipping_refund_cents"] = state.get("requested_shipping")
    patch = reset_stale_confirmation_state(state, changes=changes)
    guard_state: GuardState = state
    guard_state.update(patch)
    state["requested_goods"] = state.get("refund_cents")
    state["requested_shipping"] = state.get("shipping_refund_cents")
    state["pending_proposal"] = None


def close_claim(visit: Visit, message: str, event: str) -> None:
    state = visit.state
    binding = AfterSalesState(
        bound_order_id=state.get("bound_order_id"),
        bound_item_id=state.get("bound_item_id"),
        bound_order_version=state.get("bound_order_version"),
    )
    state.update(
        AfterSalesState(
            fsm_state="INIT",
            intent=None,
            order_hint=None,
            item_hint=None,
            bound_order_id=None,
            bound_order_version=None,
            bound_item_id=None,
            reason_code=None,
            reason=None,
            target_sku_id=None,
            new_address=None,
            refund_cents=None,
            shipping_refund_cents=None,
            eligibility_result=None,
            refund_quote=None,
            confirmation_snapshot=None,
            user_confirmed=False,
        )
    )
    state.update(
        AfterSalesState(
            requested_goods=None,
            requested_shipping=None,
            mutation_receipt=None,
            escalation_info=None,
            pending_proposal=None,
        )
    )
    if visit.draft_only:
        state.update(binding)
    visit.wait(fallback_reply=message, event=event)


def escalate(visit: Visit, info: dict[str, object]) -> None:
    visit.state.update(
        AfterSalesState(
            fsm_state="ESCALATED", escalation_info=info, user_confirmed=False, pending_proposal=None
        )
    )


def handle_policy(visit: Visit, decision: EligibilityResult) -> None:
    if decision.decision == "deny":
        close_claim(visit, decision.explanation, "deny")
        if visit.draft_only:
            visit.state["eligibility_result"] = decision.model_dump(mode="json")
    elif decision.decision == "require_human":
        escalate(visit, decision.model_dump(mode="json"))
        visit.event = "require_human"


def _identify(visit: Visit, call: ToolCallProposal, result: ToolResult) -> None:
    state = visit.state
    if call.name == "list_user_orders":
        orders = result.facts.get("orders")
        if not isinstance(orders, list):
            return
        ids = [
            o["order_id"]
            for o in orders
            if isinstance(o, dict) and isinstance(o.get("order_id"), str)
        ]
        if not state.get("order_hint"):
            if (
                len(ids) == 1
                and call.args.get("status") is None
                and call.args.get("limit", 20) != 1
            ):
                state["order_hint"] = ids[0]
            elif ids:
                visit.wait(fallback_reply="请确认要处理的订单号：" + "、".join(ids))
        return
    if call.name != "get_order_detail":
        return
    detail = OrderDetailDTO.model_validate(result.facts)
    expected = state.get("bound_order_id") or state.get("order_hint")
    if detail.order_id != expected or detail.user_id != state.get("user_id"):
        visit.wait(fallback_reply="请提供要处理的订单号。")
        return
    state.update(
        AfterSalesState(bound_order_id=detail.order_id, bound_order_version=detail.version)
    )
    if state.get("intent") != "CHANGE_ADDRESS":
        ids = [line.item_id for line in detail.items]
        hint = state.get("item_hint")
        if hint in ids:
            state["bound_item_id"] = hint
        elif hint is None and len(ids) == 1:
            state["bound_item_id"] = ids[0]
        else:
            visit.wait(fallback_reply="请确认要处理的订单子项：" + "、".join(ids))


def _eligibility(visit: Visit, call: ToolCallProposal, result: ToolResult) -> None:
    state = visit.state
    args = call.args
    if args.get("order_id") != state.get("bound_order_id"):
        return
    if call.name == "calculate_refund_quote":
        quote = RefundQuote.model_validate(result.facts)
        if (
            state.get("intent") in ("RETURN_REFUND", "REFUND_ONLY")
            and quote.order_id == state.get("bound_order_id")
            and quote.item_ids == (state.get("bound_item_id"),)
            and quote.reason_code == state.get("reason_code")
        ):
            state["refund_quote"] = result.facts
        return
    if call.name != "check_after_sales_eligibility":
        return
    if (
        args.get("action_type"),
        args.get("item_id"),
        args.get("reason_code"),
        args.get("target_sku_id"),
        args.get("requested_refund_cents"),
    ) != (
        state.get("intent"),
        state.get("bound_item_id"),
        state.get("reason_code"),
        state.get("target_sku_id"),
        state.get("requested_goods"),
    ):
        return
    decision = EligibilityResult.model_validate(result.facts)
    state["eligibility_result"] = result.facts
    version = decision.facts.get("order_version")
    if type(version) is int and version > 0:
        state["bound_order_version"] = version
    handle_policy(visit, decision)


def _ready(visit: Visit) -> bool:
    state = visit.state
    if visit.node == "IDENTIFY_ORDER":
        if can_enter_check_eligibility(state):
            state["fsm_state"] = "CHECK_ELIGIBILITY"
            return True
        return False
    if state.get("intent") in ("REFUND_ONLY", "RETURN_REFUND"):
        raw, eligibility = state.get("refund_quote"), state.get("eligibility_result")
        if not raw or not eligibility:
            return False
        quote = RefundQuote.model_validate(raw)
        goods = EligibilityResult.model_validate(eligibility).facts.get("refund_cents")
        if type(goods) is not int:
            return False
        shipping = state.get("requested_shipping")
        limit = max_claim_shipping_refund(state.get("intent"), goods, quote)
        if shipping is None:
            shipping = limit
        elif shipping > limit and quote.order_version == state.get("bound_order_version"):
            visit.wait(
                fallback_reply=f"本次申请最多可退原运费 {limit} 分，请修改原运费退款金额。",
                eligible_goods_cents=goods,
            )
            return True
        state.update(AfterSalesState(refund_cents=goods, shipping_refund_cents=shipping))
    card = prepare_confirmation_snapshot(state)
    if card is None:
        return False
    state.update(
        AfterSalesState(
            confirmation_snapshot=card.model_dump(mode="json"),
            user_confirmed=False,
            fsm_state="AWAITING_USER_CONFIRM",
        )
    )
    return True


def _clarification(visit: Visit) -> str:
    if visit.node == "IDENTIFY_ORDER":
        return "请补充要处理的订单号或商品子项。"
    return "请核对售后原因、金额、换货规格或新地址，以便重新核验资格。"


def _supplement_request(state: AfterSalesState, changes: ConfirmationChanges) -> None:
    # Resolving an unknown order/item keeps the request already given by the buyer.
    if all(
        new is None or old is None or new == old
        for new, old in (
            (changes.order_id, state.get("bound_order_id") or state.get("order_hint")),
            (changes.item_id, state.get("bound_item_id") or state.get("item_hint")),
            (changes.intent, state.get("intent")),
        )
    ):
        changes = ConfirmationChanges.model_validate(
            {
                "new_address": state.get("new_address"),
                "target_sku_id": state.get("target_sku_id"),
                "refund_cents": state.get("requested_goods"),
                "shipping_refund_cents": state.get("requested_shipping"),
                "item_id": state.get("bound_item_id") or state.get("item_hint"),
                **changes.model_dump(exclude_none=True),
            },
            strict=True,
        )
    apply_changes(state, changes)


def _extract_supplement(visit: Visit) -> None:
    answer = visit.ask(
        "仅从买家最新一句提取新增或修改的线索；无变更返回空对象。金额以分计。",
        {},
        ConfirmationChanges,
    )
    if answer.tool_calls:
        for call in answer.tool_calls:
            visit.reject_unbound_call(call)
        visit.wait(fallback_reply=_clarification(visit), event="tool_blocked")
        return
    try:
        changes = answer.parse_structured(ConfirmationChanges)
    except ValidationError:
        visit.wait(fallback_reply=_clarification(visit))
        return
    if changes.model_dump(exclude_none=True):
        _supplement_request(visit.state, changes)


def _missing_eligibility_input(state: AfterSalesState) -> str | None:
    if state.get("intent") == "CHANGE_ADDRESS":
        return None if state.get("new_address") else "请提供新的收货地址。"
    if not state.get("reason") or not state.get("reason_code"):
        return "请补充本次售后的具体原因。"
    if state.get("intent") == "EXCHANGE" and not state.get("target_sku_id"):
        return "请选择要换的商品规格。"
    return None


def read_node(visit: Visit) -> None:
    state = visit.state
    if visit.read_budget() <= 0:
        visit.wait(fallback_reply=_clarification(visit), event="tool_budget_exhausted")
        return
    if visit.new_turn:
        _extract_supplement(visit)
        if state["reply"] or state["fsm_state"] != visit.node:
            return
    if visit.node == "CHECK_ELIGIBILITY" and (missing := _missing_eligibility_input(state)):
        visit.wait(fallback_reply=missing)
        return
    instruction = (
        "查单或查资格。只用当前工具取得事实，每个请求都必须与当前诉求对应。"
        "查单先按线索查明细；没有线索时列出买家订单。现金售后查询资格和单件报价；"
        "仅当买家指定商品退款金额时才传 requested_refund_cents。换货核验目标规格。"
    )
    facts = {
        k: val
        for k, val in state.items()
        if k
        not in (
            "messages",
            "user_message",
            "candidate_reply",
            "visual_evidences",
            "specialist_subtask_id",
            "session_write_count",
            "injection_risk",
            "output_strict_mode",
            "turn_trace",
            "confirmation_snapshot",
            "pending_proposal",
            "reply",
        )
    }
    if visit.previous:
        facts["上次工具回执"] = [c.result.model_dump(mode="json") for c in visit.previous[-1].calls]
    reply = visit.ask(instruction, facts)
    if not reply.tool_calls:
        visit.wait(reply.text, fallback_reply=_clarification(visit))
        return
    for call in reply.tool_calls:
        if visit.read_budget() <= 0:
            break
        result = visit.dispatch([call])
        if result.error_code == ErrorCode.TOOL_NOT_ALLOWED_IN_STATE:
            visit.wait(fallback_reply=_clarification(visit), event="tool_blocked")
            return
        if result.ok:
            if visit.node == "IDENTIFY_ORDER":
                _identify(visit, call, result)
            else:
                _eligibility(visit, call, result)
        if state["reply"] or state["fsm_state"] == "ESCALATED":
            return
    if not _ready(visit) and visit.read_budget() <= 0:
        visit.wait(fallback_reply=_clarification(visit), event="tool_budget_exhausted")
