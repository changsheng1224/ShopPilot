"""Adapt one buyer turn of the existing after-sales FSM to a supervisor task slot."""

import json
from typing import cast

from pydantic import JsonValue, TypeAdapter

from shoppilot.agents.base import (
    DomainToolRunner,
    SpecialistContext,
    SpecialistResult,
    SpecialistTools,
)
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import FsmTurnTrace
from shoppilot.contracts.guardrail import InjectionRisk, OutputFactContext
from shoppilot.contracts.multi_agent import SubtaskOutput, SubtaskSlot, SubtaskStatus
from shoppilot.contracts.multimodal import VisualEvidence
from shoppilot.contracts.tool_scope import DOMAIN_ALLOWED_TOOLS as TOOL_SCOPES
from shoppilot.graphs.after_sales_fsm import run_after_sales_segment
from shoppilot.graphs.state import AfterSalesState
from shoppilot.guardrails.input_guard import wrap_untrusted_text
from shoppilot.multimodal import visual_evidence_for_prompt

DOMAIN_ALLOWED_TOOLS = TOOL_SCOPES["after_sales"]
_STATE = TypeAdapter(AfterSalesState)


def _restore(tools: SpecialistTools) -> AfterSalesState:
    slot = tools.slot
    actor = tools.actor_user_id
    if not actor or slot.domain != "after_sales" or slot.status not in ("active", "awaiting_user"):
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "售后任务未开放。")
    binding = slot.domain_state.get("active_binding")
    pending = slot.domain_state.get("pending_disambiguation") is True
    if "user_id" not in slot.domain_state:
        initial = AfterSalesState(
            user_id=actor,
            session_id=tools.session_id,
            specialist_subtask_id=slot.subtask_id,
            order_hint=slot.order_id,
            item_hint=slot.item_id,
            fsm_state="INIT",
        )
        if isinstance(binding, dict):
            # The slot stores the binding as JSON; the FSM state reads that same object.
            initial["active_binding"] = cast(dict[str, object], binding)
        if pending:
            initial["pending_disambiguation"] = True
        return initial
    state = _STATE.validate_python(slot.domain_state, strict=True)
    if (state.get("user_id"), state.get("session_id"), state.get("specialist_subtask_id")) != (
        actor,
        tools.session_id,
        slot.subtask_id,
    ):
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到售后事项。")
    saved_version = state.get("bound_order_version")
    if saved_version is not None and (slot.order_id, slot.item_id, slot.order_version) != (
        state.get("bound_order_id") or state.get("order_hint"),
        state.get("bound_item_id") or state.get("item_hint"),
        saved_version,
    ):
        raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "售后槽位与确认记录不符。")
    if "active_binding" not in state and isinstance(binding, dict):
        state["active_binding"] = cast(dict[str, object], binding)
    if pending:
        state["pending_disambiguation"] = True
    return state


def save_after_sales_slot(
    slot: SubtaskSlot, state: AfterSalesState, status: SubtaskStatus
) -> SubtaskSlot:
    state.pop("candidate_reply", None)
    # The parent supplies the current quota again for preparation and for settlement.
    state.pop("session_write_count", None)
    checkpoint = TypeAdapter(dict[str, JsonValue]).validate_python(state)
    return slot.model_copy(
        update={
            "status": status,
            "domain_state": checkpoint,
            "order_id": state.get("bound_order_id") or state.get("order_hint"),
            "item_id": state.get("bound_item_id") or state.get("item_hint"),
            "order_version": state.get("bound_order_version"),
        }
    )


def _project(
    slot: SubtaskSlot, state: AfterSalesState, facts: OutputFactContext
) -> SpecialistResult:
    trace = FsmTurnTrace.model_validate(state["turn_trace"])
    event = trace.nodes[-1].event
    status: SubtaskStatus
    if state.get("pending_proposal"):
        status = "active"
    elif state["fsm_state"] == "ESCALATED":
        status = "escalated"
    elif event == "cancel":
        status = "abandoned"
    elif state["fsm_state"] == "SETTLED" or event == "deny":
        status = "completed"
    else:
        status = "awaiting_user"
    if facts.mutation_receipt and facts.mutation_receipt.entity_type == "order":
        state["bound_order_version"] = facts.mutation_receipt.new_version
    saved = save_after_sales_slot(slot, state, status)
    saved.domain_state["allowed_amounts_cents"] = list(facts.allowed_amounts_cents)
    if state.get("pending_proposal"):
        return SpecialistResult(saved)
    evidence = facts.model_dump(mode="json", exclude_none=True)
    evidence.update(
        order_id=saved.order_id,
        item_id=saved.item_id,
        order_version=saved.order_version,
        injection_risk=state.get("injection_risk", "none"),
        event=event,
    )
    if state.get("eligibility_result"):
        evidence["eligibility_result"] = state["eligibility_result"]
    return SpecialistResult(
        saved,
        SubtaskOutput(
            subtask_id=slot.subtask_id,
            domain="after_sales",
            status=status,
            structured_facts=evidence,
            allowed_amounts_cents=facts.allowed_amounts_cents,
            mutation_receipt=facts.mutation_receipt,
            draft_message=state["reply"],
            user_action_needed=state["reply"] if status == "awaiting_user" else None,
        ),
    )


class AfterSalesAgent:
    def run(self, context: SpecialistContext) -> SpecialistResult:
        result = self._advance(context, single_step=False)
        assert isinstance(result, SpecialistResult)
        return result

    def advance_step(self, context: SpecialistContext) -> SpecialistResult | SubtaskSlot:
        return self._advance(context, single_step=True)

    def _advance(
        self, context: SpecialistContext, *, single_step: bool
    ) -> SpecialistResult | SubtaskSlot:
        tools = context.tools
        state = _restore(tools)
        if state.get("pending_proposal") or (
            not single_step and state.get("fsm_state") == "EXECUTE_MUTATION"
        ):
            raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "请先恢复已保存的售后提案。")
        if context.turn_index < state.get("turn_index", 0) or (
            context.turn_index == state.get("turn_index")
            and (not single_step or state.get("reply"))
        ):
            raise ShopPilotDomainError(ErrorCode.INVALID_STATE, "售后确认需要新的买家轮次。")
        old = TypeAdapter(list[VisualEvidence]).validate_python(state.get("visual_evidences", []))
        images = {e.attachment_id: e for e in (*old, *context.visual_evidences)}
        state["visual_evidences"] = [e.model_dump(mode="json") for e in images.values()]
        state["user_message"] = context.raw_buyer_message
        state["turn_index"] = context.turn_index
        prompt = wrap_untrusted_text(
            "tool_fact",
            json.dumps(
                {
                    "本事项": context.spec.goal,
                    "共享线索": context.spec.shared_facts,
                    "订单线索": tools.slot.order_id,
                    "子项线索": tools.slot.item_id,
                },
                ensure_ascii=False,
            ),
        )
        risk: InjectionRisk = tools.injection_risk
        for image in images.values():
            label = (
                "模型推断，需人工复核，不可视为已核实事实"
                if image.needs_human_review
                else "模型推断，仅作办理线索"
            )
            prompt += "\n" + label + "：" + visual_evidence_for_prompt(image)
            if image.injection_risk == "high" or risk == "none":
                risk = image.injection_risk
        state, facts = tools.advance_after_sales(
            state, context.model, prompt, risk, single_step=single_step
        )
        if single_step and not state.get("pending_proposal") and not state["reply"]:
            return save_after_sales_slot(tools.slot, state, "active")
        return _project(tools.slot, state, facts)


def commit_after_sales_proposal(tools: DomainToolRunner) -> SpecialistResult:
    state = _restore(tools)
    state["session_write_count"] = tools.guard.session_write_count
    state, facts = run_after_sales_segment(
        state,
        None,
        tools.context,
        tools.middleware.settings,
        allowed=tools.parent_tools,
        budget=tools.remaining,
        parent_risk=tools.injection_risk,
    )
    return _project(tools.slot, state, facts)
