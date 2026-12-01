"""Structured handoff packages, with a deterministic suggestion fallback."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Self, cast
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import JsonValue, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from shoppilot.contracts.common import ReadModel
from shoppilot.contracts.dto import OrderDetailDTO
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.handoff import HandoffPackage
from shoppilot.contracts.multi_agent import DisputeEvidenceBundle
from shoppilot.contracts.multimodal import VisualEvidence
from shoppilot.contracts.task_stack import TaskFrame
from shoppilot.db.models import HandoffPackageRecord, SessionMessage, SupportSession
from shoppilot.handoff.triggers import HandoffTrigger
from shoppilot.llm.provider import ChatModelProtocol
from shoppilot.services.queries_orders import get_order_detail

_SUGGESTION_PROMPT = (
    "你只给人工坐席写 1 到 2 条中文处置建议。"
    "返回 JSON 对象，字段 suggested_actions 是这些建议。"
    "不要声称已经退款、改地址或创建工单，也不要给买家直接发送。"
)
_FALLBACK = {
    "NEGATIVE_SENTIMENT": "先根据订单事实安抚买家，再决定是否继续人工处理。",
    "AMOUNT_EXCEEDED": "核对最新实付和可退金额后，再决定是否特批。",
    "DISPUTE_ARBITRATION": "核对争议证据后，再决定是否升级裁决。",
    "REPEATED_FAILURE": "根据会话记录向买家确认具体订单和诉求。",
}


class DeskSuggestions(ReadModel):
    suggested_actions: tuple[str, ...]

    def cleaned(self) -> Self:
        actions = tuple(item.strip() for item in self.suggested_actions if item.strip())
        if not 1 <= len(actions) <= 2:
            raise ValueError("Desk suggestions must contain one or two items.")
        return self.model_copy(update={"suggested_actions": actions})


def build_and_save_handoff_package(
    session: Session,
    *,
    session_id: str,
    trigger: HandoffTrigger,
    order_ids: tuple[str, ...] = (),
    frames: tuple[TaskFrame, ...] = (),
    visual_evidence: tuple[VisualEvidence, ...] = (),
    dispute_evidence: tuple[DisputeEvidenceBundle, ...] = (),
    model: ChatModelProtocol | None = None,
    pending_decision: JsonValue | None = None,
) -> HandoffPackage:
    row = session.get(SupportSession, session_id)
    if row is None:
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "Session not found.")
    orders = _orders(session, row.user_id, order_ids, frames)
    messages = session.scalars(
        select(SessionMessage)
        .where(SessionMessage.session_id == session_id)
        .order_by(SessionMessage.created_at, SessionMessage.message_id)
    ).all()
    suggestions, fallback = _suggestions(model, trigger, orders)
    package = HandoffPackage(
        handoff_id=uuid4().hex,
        session_id=session_id,
        user_id=row.user_id,
        reason_code=trigger.reason_code,
        customer_summary=_summary(trigger, orders),
        bound_entities=tuple(frame.binding.model_dump(mode="json") for frame in frames),
        task_frames=tuple(frame.model_dump(mode="json") for frame in frames),
        order_snapshots=tuple(order.model_dump(mode="json") for order in orders),
        shipment_snapshots=tuple(
            shipment.model_dump(mode="json") for order in orders for shipment in order.shipments
        ),
        policy_hits=trigger.policy_hits,
        evidence_items=_evidence(visual_evidence, dispute_evidence, messages, row.user_id),
        pending_decision=(
            trigger.pending_decision_summary if pending_decision is None else pending_decision
        ),
        suggested_actions=suggestions,
        deterministic_fallback=fallback,
        created_at=datetime.now(UTC),
    )
    session.add(
        HandoffPackageRecord(
            handoff_id=package.handoff_id,
            session_id=session_id,
            user_id=row.user_id,
            reason_code=package.reason_code,
            deterministic_fallback=package.deterministic_fallback,
            package_json=_json_object(package),
        )
    )
    session.flush()
    return package


def _orders(
    session: Session, user_id: str, order_ids: tuple[str, ...], frames: tuple[TaskFrame, ...]
) -> tuple[OrderDetailDTO, ...]:
    wanted: list[str] = []
    for order_id in order_ids:
        if order_id not in wanted:
            wanted.append(order_id)
    for frame in frames:
        bound_order = frame.binding.order_id
        if bound_order is not None and bound_order not in wanted:
            wanted.append(bound_order)
    found: list[OrderDetailDTO] = []
    for order_id in wanted:
        detail = get_order_detail(session, order_id)
        if detail is not None and detail.user_id == user_id:
            found.append(detail)
    return tuple(found)


def _evidence(
    visual: tuple[VisualEvidence, ...],
    disputes: tuple[DisputeEvidenceBundle, ...],
    messages: Sequence[SessionMessage],
    user_id: str,
) -> tuple[JsonValue, ...]:
    items: list[JsonValue] = [_dump(item) for item in visual]
    items.extend(_dump(item) for item in disputes if item.user_id == user_id)
    items.extend(
        {"source": "session_message", "sender": message.sender, "content": message.content}
        for message in messages
    )
    return tuple(items)


def _suggestions(
    model: ChatModelProtocol | None, trigger: HandoffTrigger, orders: tuple[OrderDetailDTO, ...]
) -> tuple[tuple[str, ...], bool]:
    if model is not None:
        try:
            reply = model.invoke(
                [
                    SystemMessage(content=_SUGGESTION_PROMPT),
                    HumanMessage(content=_prompt_facts(trigger, orders)),
                ],
                response_schema=DeskSuggestions,
            )
            return reply.parse_structured(DeskSuggestions).cleaned().suggested_actions, False
        except TimeoutError:
            pass
        except ShopPilotDomainError as exc:
            if exc.error_code != ErrorCode.LLM_UNAVAILABLE:
                raise
        except (ValidationError, ValueError):
            pass
    return _fallback_actions(trigger, orders), True


def _fallback_actions(
    trigger: HandoffTrigger, orders: tuple[OrderDetailDTO, ...]
) -> tuple[str, ...]:
    lead = _FALLBACK[trigger.reason_code]
    if not orders:
        return (lead,)
    order = orders[0]
    yuan = f"{order.paid_cents // 100}.{order.paid_cents % 100:02d}"
    return (lead, f"订单 {order.order_id} 当前实付 {yuan} 元。")


def _summary(trigger: HandoffTrigger, orders: tuple[OrderDetailDTO, ...]) -> str:
    order_ids = "、".join(order.order_id for order in orders)
    if order_ids:
        return f"{trigger.pending_decision_summary} 关联订单：{order_ids}。"
    return trigger.pending_decision_summary


def _prompt_facts(trigger: HandoffTrigger, orders: tuple[OrderDetailDTO, ...]) -> str:
    return json.dumps(
        {
            "reason_code": trigger.reason_code,
            "pending_decision": trigger.pending_decision_summary,
            "policy_hits": list(trigger.policy_hits),
            "orders": [
                {
                    "order_id": order.order_id,
                    "status": order.status,
                    "paid_cents": order.paid_cents,
                }
                for order in orders
            ],
        },
        ensure_ascii=False,
    )


def _dump(model: ReadModel) -> JsonValue:
    dumped = model.model_dump(mode="json")
    if not isinstance(dumped, dict):
        raise TypeError("Structured evidence must dump to an object.")
    return dumped


def _json_object(package: HandoffPackage) -> dict[str, object]:
    dumped = _dump(package)
    if not isinstance(dumped, dict):
        raise TypeError("Handoff package must dump to an object.")
    return cast(dict[str, object], dumped)
