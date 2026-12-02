"""Business proposals and receipt-bound execution in an isolated single-agent trial."""

from dataclasses import dataclass, field
from uuid import uuid4

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from shoppilot.contracts.common import Identifier, MutationResult, ReadModel
from shoppilot.contracts.confirmation import PROPOSAL_SCHEMAS, AddressProposal, ClaimProposal
from shoppilot.contracts.dto import AfterSalesDTO, AfterSalesType, DisputeTicketDTO, OrderDetailDTO
from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.guardrail import OutputFactContext
from shoppilot.contracts.handoff import HandoffPackage, HandoffReasonCode
from shoppilot.contracts.policy import EligibilityResult, RefundQuote
from shoppilot.contracts.tools import ToolResult
from shoppilot.db.models import AfterSales, DisputeTicket, HandoffPackageRecord
from shoppilot.guardrails.domain_facts import read_amounts
from shoppilot.handoff.ownership import transition_to_pending_handoff
from shoppilot.llm import ToolCallProposal, ToolSpec
from shoppilot.services.idempotency import canonical_request_hash
from shoppilot.tools import ToolContext, invoke_tool, list_tools
from shoppilot.tools.write_tools import CancelProposal, RegistrationProposal


class AfterSalesProposal(ClaimProposal):
    after_sales_type: AfterSalesType
    target_sku_id: Identifier | None = None


class DisputeProposal(RegistrationProposal):
    category: Identifier


class TransferProposal(ReadModel):
    reason_code: HandoffReasonCode
    summary: Identifier
    order_ids: tuple[Identifier, ...] = ()
    policy_hits: tuple[Identifier, ...] = ()
    suggested_actions: tuple[Identifier, ...] = ()


_BUSINESS: dict[str, type[ReadModel]] = {
    "update_shipping_address": AddressProposal,
    "cancel_order": CancelProposal,
    "create_after_sales_request": AfterSalesProposal,
    "register_expedite_shipment": RegistrationProposal,
    "escalate_to_human_ticket": DisputeProposal,
    "transfer_to_human": TransferProposal,
}


def baseline_tool_specs() -> tuple[ToolSpec, ...]:
    specs = []
    for tool in list_tools():
        schema = _BUSINESS[tool.name] if tool.risk_level == "write" else tool.args_schema
        description = tool.description
        if schema is AfterSalesProposal:
            description += (
                " 退款须先取得同订单、子项及原因的报价；换货填写 target_sku_id，两项金额填零。"
            )
        specs.append(
            ToolSpec(name=tool.name, description=description, parameters=schema.model_json_schema())
        )
    specs.append(
        ToolSpec(
            name="transfer_to_human",
            description="提交交接摘要、相关订单号、适用政策和建议操作供人工跟进。",
            parameters=TransferProposal.model_json_schema(),
        )
    )
    return tuple(specs)


def _failure(name: str, notice: str, code: ErrorCode = ErrorCode.INVALID_STATE) -> ToolResult:
    return ToolResult(
        tool_name=name, risk_level="write", ok=False, error_code=code, policy_notice=notice
    )


@dataclass
class ReceiptBindings:
    """Owned by exactly one trial, buyer and support session."""

    versions: dict[str, int] = field(default_factory=dict)
    quotes: dict[tuple[str, str, str], RefundQuote] = field(default_factory=dict)

    def observe(self, result: ToolResult) -> None:
        if not result.ok:
            return
        if result.tool_name == "get_order_detail":
            order = OrderDetailDTO.model_validate(result.facts)
            self.versions[order.order_id] = order.version
        elif result.tool_name == "calculate_refund_quote":
            quote = RefundQuote.model_validate(result.facts)
            self.versions[quote.order_id] = quote.order_version
            if len(quote.item_ids) == 1:
                self.quotes[quote.order_id, quote.item_ids[0], quote.reason_code] = quote
        elif result.tool_name == "check_after_sales_eligibility":
            facts = EligibilityResult.model_validate(result.facts).facts
            key, version = facts.get("order_id"), facts.get("order_version")
            if isinstance(key, str) and type(version) is int:
                self.versions[key] = version

    def execute(self, ctx: ToolContext, call: ToolCallProposal) -> ToolResult:
        name = call.name
        schema = _BUSINESS.get(name)
        if schema is None:
            result = invoke_tool(ctx, name, call.args)
            self.observe(result)
            return result
        try:
            proposal = schema.model_validate(call.args)
            if isinstance(proposal, AfterSalesProposal):
                proposal = PROPOSAL_SCHEMAS[proposal.after_sales_type].model_validate(
                    proposal.model_dump(exclude_none=True), strict=True
                )
        except ValidationError as exc:
            fields = ", ".join(
                ".".join(map(str, err["loc"])) for err in exc.errors(include_input=False)
            )
            return _failure(name, f"业务参数无效：{fields}", ErrorCode.VALIDATION_ERROR)
        if isinstance(proposal, TransferProposal):
            return self._transfer(ctx, proposal)
        args = proposal.model_dump(mode="json")
        if isinstance(proposal, ClaimProposal) and args["after_sales_type"] != "EXCHANGE":
            quote = self.quotes.get((proposal.order_id, proposal.item_id, proposal.reason_code))
            if quote is None:
                return _failure(
                    name, "请先按此订单、子项和原因调用 calculate_refund_quote 获取单件报价。"
                )
            args.update(
                quote=quote.model_dump(mode="json"), expected_order_version=quote.order_version
            )
        elif isinstance(proposal, (ClaimProposal, CancelProposal, AddressProposal)):
            version = self.versions.get(proposal.order_id)
            if version is None:
                return _failure(name, "请先读取该订单详情或资格，取得订单版本。")
            args[
                "expected_order_version"
                if isinstance(proposal, ClaimProposal)
                else "expected_version"
            ] = version
        args["idempotency_key"] = canonical_request_hash(
            {
                "session": ctx.support_session_id,
                "buyer": ctx.actor_user_id,
                "tool": name,
                "args": args,
            }
        )
        return invoke_tool(ctx, name, args)

    @staticmethod
    def _transfer(ctx: ToolContext, proposal: TransferProposal) -> ToolResult:
        assert ctx.support_session_id is not None and ctx.actor_user_id is not None
        existing = latest_handoff(ctx.session, ctx.support_session_id)
        if existing is None:
            snapshots = []
            for order_id in dict.fromkeys(proposal.order_ids):
                result = invoke_tool(ctx, "get_order_detail", {"order_id": order_id})
                if not result.ok:
                    return _failure(
                        "transfer_to_human",
                        "无法读取指定订单。",
                        result.error_code or ErrorCode.NOT_FOUND,
                    )
                snapshots.append(result.facts)
            transition_to_pending_handoff(ctx.session, ctx.support_session_id, proposal.reason_code)
            package = HandoffPackage(
                handoff_id=uuid4().hex,
                session_id=ctx.support_session_id,
                user_id=ctx.actor_user_id,
                reason_code=proposal.reason_code,
                customer_summary=proposal.summary,
                order_snapshots=tuple(snapshots),
                policy_hits=proposal.policy_hits,
                suggested_actions=proposal.suggested_actions,
                deterministic_fallback=False,
                created_at=ctx.instant(),
            )
            existing = HandoffPackageRecord(
                handoff_id=package.handoff_id,
                session_id=package.session_id,
                user_id=package.user_id,
                reason_code=package.reason_code,
                deterministic_fallback=False,
                package_json=package.model_dump(mode="json"),
            )
            ctx.session.add(existing)
            ctx.session.commit()
        return ToolResult(
            ok=True,
            risk_level="write",
            tool_name="transfer_to_human",
            facts={"handoff_id": existing.handoff_id, "reason_code": existing.reason_code},
        )


def latest_handoff(session: Session, session_id: str) -> HandoffPackageRecord | None:
    return session.scalar(
        select(HandoffPackageRecord)
        .where(HandoffPackageRecord.session_id == session_id)
        .order_by(HandoffPackageRecord.created_at.desc(), HandoffPackageRecord.handoff_id.desc())
        .limit(1)
    )


@dataclass
class TurnFacts:
    read_amounts: set[int] = field(default_factory=set)
    mutations: list[OutputFactContext] = field(default_factory=list)

    def observe(self, ctx: ToolContext, result: ToolResult) -> None:
        if not result.ok:
            return
        if result.risk_level == "read":
            assert ctx.actor_user_id is not None
            self.read_amounts.update(read_amounts(result, ctx.actor_user_id, None))
            if result.tool_name == "calculate_refund_quote":
                quote = RefundQuote.model_validate(result.facts)
                self.read_amounts.update(
                    OutputFactContext(
                        fsm_state="INIT", intent="RETURN_REFUND", refund_quote=quote
                    ).allowed_amounts_cents
                )
        elif result.tool_name != "transfer_to_human":
            receipt = MutationResult.model_validate(result.facts)
            facts = self._mutation(ctx, result.tool_name, receipt)
            self.mutations.append(facts)

    @staticmethod
    def _mutation(ctx: ToolContext, name: str, receipt: MutationResult) -> OutputFactContext:
        if name == "create_after_sales_request":
            case = AfterSalesDTO.model_validate(ctx.session.get_one(AfterSales, receipt.entity_id))
            return OutputFactContext(
                fsm_state="SETTLED",
                intent=case.after_sales_type,
                mutation_receipt=receipt,
                after_sales=case,
            )
        if name == "update_shipping_address":
            return OutputFactContext(
                fsm_state="SETTLED", intent="CHANGE_ADDRESS", mutation_receipt=receipt
            )
        if name == "cancel_order":
            return OutputFactContext(
                fsm_state="SETTLED",
                confirmed_cancel_order_id=receipt.entity_id,
                mutation_receipt=receipt,
            )
        ticket = DisputeTicketDTO.model_validate(
            ctx.session.get_one(DisputeTicket, receipt.entity_id)
        )
        return OutputFactContext(
            fsm_state="SETTLED", confirmed_ticket=ticket, mutation_receipt=receipt
        )

    def projections(self) -> tuple[OutputFactContext, tuple[OutputFactContext, ...]]:
        primary = self.mutations[-1] if self.mutations else OutputFactContext(fsm_state="INIT")
        amounts = self.read_amounts.union(
            *(facts.allowed_amounts_cents for facts in self.mutations)
        )
        projection = primary.model_copy(
            update={"extra_allowed_amounts_cents": tuple(sorted(amounts))}
        )
        return projection, tuple(self.mutations[:-1])
