"""Collect buyer testimony and order evidence; leave liability decisions to a human."""

from pydantic import Field, JsonValue, TypeAdapter, ValidationError

from shoppilot.agents.base import DomainToolRunner, SpecialistContext, SpecialistResult
from shoppilot.agents.interaction import SpecialistTurn
from shoppilot.contracts.common import Identifier, ReadModel
from shoppilot.contracts.confirmation import TicketRegistration
from shoppilot.contracts.dto import OrderDetailDTO, OrderSummaryDTO, ShipmentDTO
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.multi_agent import DisputeEvidenceBundle, SubtaskOutput, SubtaskSlot
from shoppilot.contracts.multimodal import VisualEvidence
from shoppilot.contracts.tool_scope import DOMAIN_ALLOWED_TOOLS as TOOL_SCOPES
from shoppilot.llm import ToolCallProposal
from shoppilot.policies.dispute import DisputeKind, assess_dispute_evidence

DOMAIN_ALLOWED_TOOLS = TOOL_SCOPES["dispute"]


class Intake(ReadModel):
    kind: DisputeKind | None = None
    order_id: Identifier | None = None
    tracking_no: Identifier | None = None
    statement: Identifier | None = None
    promise: Identifier | None = None
    actual: Identifier | None = None
    escalation_request: Identifier | None = None


class Testimony(ReadModel):
    text: Identifier
    turn: int


class Collection(ReadModel):
    session_id: Identifier
    subtask_id: Identifier
    actor: Identifier
    kind: DisputeKind | None = None
    order_id: Identifier | None = None
    tracking_no: Identifier | None = None
    testimony: dict[str, Testimony] = Field(default_factory=dict)
    images: tuple[VisualEvidence, ...] = ()


def _call(name: str, **args: JsonValue) -> ToolCallProposal:
    return ToolCallProposal(id=name, name=name, args=args)


def _question(
    turn: SpecialistTurn, data: Collection, message: str, *missing: str
) -> SpecialistResult:
    if missing:
        turn.facts["missing_evidence"] = list(missing)
    return turn.finish("awaiting_user", message, state={"collection": data.model_dump(mode="json")})


def _buyer_excerpt(message: str, extracted: str | None) -> str | None:
    if not extracted:
        return None
    if extracted in message and any(ch.isalnum() for ch in extracted):
        return extracted

    # Ignore pauses and spacing, but retain signs, decimal points and the buyer's actual words.
    def substantive(ch: str) -> bool:
        return not ch.isspace() and ch not in "，,、。！？!?；;：:"

    needle = "".join(ch for ch in extracted if substantive(ch))
    if not any(ch.isalnum() for ch in needle):
        return None
    positions = [i for i, ch in enumerate(message) if substantive(ch)]
    start = "".join(message[i] for i in positions).find(needle)
    if start < 0:
        return None
    return message[positions[start] : positions[start + len(needle) - 1] + 1]


def _gather(turn: SpecialistTurn, data: Collection, intake: Intake) -> Collection:
    context = turn.context
    changes = {} if intake.kind and data.kind and intake.kind != data.kind else dict(data.testimony)
    for field, value in (
        ("statement", intake.statement),
        ("promise", intake.promise),
        ("actual", intake.actual),
    ):
        if excerpt := _buyer_excerpt(context.raw_buyer_message, value):
            changes[field] = Testimony(text=excerpt, turn=context.turn_index)
    images = {e.attachment_id: e for e in (*data.images, *context.visual_evidences)}
    for evidence in images.values():
        context.tools.observe_risk(evidence.injection_risk)
    return data.model_copy(
        update={
            "kind": intake.kind or data.kind,
            "tracking_no": intake.tracking_no or data.tracking_no,
            "order_id": intake.order_id or data.order_id,
            "testimony": changes,
            "images": tuple(images.values()),
        }
    )


class DisputeAgent:
    def run(self, context: SpecialistContext) -> SpecialistResult:
        turn = SpecialistTurn(
            context, "dispute", "收集争议材料供人工判责，仅可查询或登记工单。", {}
        )
        tools = context.tools
        try:
            if not tools.actor_user_id:
                raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到买家。")
            raw = turn.slot.domain_state.get("collection")
            data = (
                Collection.model_validate(raw)
                if raw
                else Collection(
                    session_id=tools.session_id,
                    subtask_id=turn.slot.subtask_id,
                    actor=tools.actor_user_id,
                    order_id=turn.slot.order_id,
                )
            )
            if (data.session_id, data.subtask_id, data.actor) != (
                tools.session_id,
                turn.slot.subtask_id,
                tools.actor_user_id,
            ):
                raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到争议事项。")
            intake = turn.decide(
                "仅从买家最新一句提取争议线索。"
                "货损为 damage，拒签为 refusal，商家违约为 merchant_breach。"
                "statement 摘取描述争议事实的原话；promise、actual 分别摘取具体承诺和实际情况。"
                "只有买家明确要求直接升级人工时才摘取 escalation_request。查询、引用或否定不算。"
                "没有提供的字段留空，不推测订单号。",
                Intake,
                buyer_only=True,
            )
            if intake.order_id and intake.order_id not in context.raw_buyer_message:
                intake = intake.model_copy(update={"order_id": None})
            if intake.tracking_no and intake.tracking_no not in context.raw_buyer_message:
                intake = intake.model_copy(update={"tracking_no": None})
            if data.order_id and intake.order_id and intake.order_id != data.order_id:
                return _question(
                    turn, data, "当前争议已关联其他订单，请明确要办理的事项。", "争议订单号"
                )
            data = _gather(turn, data, intake)
            direct = (
                _buyer_excerpt(context.raw_buyer_message, intake.escalation_request) is not None
            )
            if not data.kind and not direct:
                return _question(
                    turn,
                    data,
                    "请说明是货损、拒签还是商家未履约，以及具体情况。",
                    "争议类型及情况说明",
                )
            if not data.order_id:
                result = turn.read(_call("list_user_orders", user_id=data.actor))
                orders = TypeAdapter(list[OrderSummaryDTO]).validate_python(result.facts["orders"])
                if len(orders) != 1:
                    options = "、".join(o.order_id for o in orders)
                    return _question(turn, data, "请指定争议订单号。" + options, "争议订单号")
                data = data.model_copy(update={"order_id": orders[0].order_id})
            assert data.order_id is not None
            order = OrderDetailDTO.model_validate(
                turn.read(_call("get_order_detail", order_id=data.order_id)).facts
            )
            tracks = turn.read(_call("get_shipment_tracking", order_id=order.order_id))
            shipments = TypeAdapter(tuple[ShipmentDTO, ...]).validate_python(
                tracks.facts["shipments"]
            )
            turn.slot = turn.slot.model_copy(
                update={"order_id": order.order_id, "order_version": order.version}
            )
            return self._register(turn, data, order, shipments, direct)
        except ValidationError:
            return turn.finish("error", "争议信息暂时无法核实。", error=ErrorCode.VALIDATION_ERROR)
        except ShopPilotDomainError as exc:
            return turn.finish("error", "争议事项暂时无法办理，请核对资料。", error=exc.error_code)

    def _register(
        self,
        turn: SpecialistTurn,
        data: Collection,
        order: OrderDetailDTO,
        shipments: tuple[ShipmentDTO, ...],
        direct: bool,
    ) -> SpecialistResult:
        statements = {k: v.text for k, v in data.testimony.items()}
        requirements = assess_dispute_evidence(
            data.kind,
            buyer_statement=statements.get("statement"),
            promise=statements.get("promise"),
            actual=statements.get("actual"),
            tracking_no=data.tracking_no,
            shipments=shipments,
            images=data.images,
        )
        turn.facts["missing_evidence"] = list(requirements.missing)
        if requirements.missing and not direct:
            return _question(turn, data, "请补充：" + "、".join(requirements.missing) + "。")
        claim = "；".join(dict.fromkeys(statements.values())) or turn.context.raw_buyer_message
        bundle = DisputeEvidenceBundle(
            dispute_type=data.kind or "unclassified",
            order_id=order.order_id,
            user_id=data.actor,
            buyer_claim=claim,
            order_snapshot=order,
            shipment_snapshots=shipments,
            visual_evidences=data.images,
            policy_hits=(requirements.rule,),
            missing_evidence=requirements.missing,
        )
        references = [
            f"order:{order.order_id}",
            *(f"shipment:{s.tracking_no}" for s in shipments),
            *(f"attachment:{e.attachment_id}" for e in data.images),
        ]
        turns = {s.turn for s in data.testimony.values()}
        if direct:
            turns.add(turn.context.turn_index)
        references.extend(f"turn:{data.session_id}:{n}" for n in sorted(turns))
        ticket = TicketRegistration(
            session_id=data.session_id,
            subtask_id=data.subtask_id,
            order_id=order.order_id,
            user_id=data.actor,
            basis="buyer_escalation" if direct else "complete_evidence",
            category=bundle.dispute_type,
            summary=claim,
            evidence_refs=tuple(references),
        )
        saved = turn.slot.model_copy(
            update={
                "domain_state": {
                    "dispute_bundle": bundle.model_dump(mode="json"),
                }
            }
        )
        result = turn.context.tools.prepare_dispute_ticket(saved, ticket)
        if not isinstance(result, SubtaskSlot):
            return turn.finish(
                "error", "争议登记未获授权。", error=result.error_code or ErrorCode.INVALID_STATE
            )
        return SpecialistResult(result)


def commit_dispute_proposal(tools: DomainToolRunner) -> SpecialistResult:
    slot = tools.slot
    if slot.domain != "dispute":
        raise ValueError("Expected a dispute proposal.")
    bundle = DisputeEvidenceBundle.model_validate(slot.domain_state.get("dispute_bundle"))
    call = ToolCallProposal.model_validate(slot.domain_state.get("pending_proposal"), strict=True)
    if (bundle.order_id, bundle.user_id) != (
        slot.order_id,
        tools.actor_user_id,
    ) or call.name != "escalate_to_human_ticket":
        raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到争议事项。")
    result = tools.commit()
    facts = tools.output_facts(call, result)
    ticket = facts.confirmed_ticket
    if ticket is None:
        final = slot.model_copy(update={"status": "error", "domain_state": {}})
        return SpecialistResult(
            final,
            SubtaskOutput(
                subtask_id=slot.subtask_id,
                domain="dispute",
                status="error",
                draft_message="争议工单尚未登记。",
                error_code=result.error_code or ErrorCode.INVALID_STATE,
            ),
        )
    bundle = bundle.model_copy(update={"ticket_id": ticket.ticket_id})
    final = slot.model_copy(
        update={
            "status": "escalated",
            "domain_state": {"dispute_bundle": bundle.model_dump(mode="json")},
        }
    )
    return SpecialistResult(
        final,
        SubtaskOutput(
            subtask_id=slot.subtask_id,
            domain="dispute",
            status="escalated",
            draft_message=f"争议已登记，工单号 {ticket.ticket_id}，请等待人工核实。",
            dispute_bundle=bundle,
            mutation_receipt=facts.mutation_receipt,
            structured_facts=facts.model_dump(mode="json", exclude_none=True),
        ),
    )
