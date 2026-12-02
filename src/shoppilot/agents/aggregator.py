"""Assemble one buyer reply while keeping each section's evidence local to its task."""

from collections.abc import Callable, Sequence

from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.guardrail import (
    ComplianceReviewResult,
    GuardrailDecision,
    OutputFactContext,
)
from shoppilot.contracts.multi_agent import AgentDomain, SubtaskOutput
from shoppilot.guardrails.output_guard import ModelComplianceReviewer, OutputComplianceGuard
from shoppilot.llm import AssistantReply, ChatModelProtocol
from shoppilot.llm.fake import ScriptRoute

type ModelFor = Callable[[ScriptRoute], ChatModelProtocol]

_TITLES: dict[AgentDomain, str] = {
    "after_sales": "售后进展",
    "sales": "选购建议",
    "order": "订单履约",
    "dispute": "争议处理",
}
_RETRY = "这项服务暂时无法完成，请稍后再试。"
_CLARIFY = "请说明您希望办理的事项。"


class _RoleReviewer:
    def __init__(self, model_for: ModelFor) -> None:
        self.model_for = model_for

    def review(self, candidate_reply: str, facts: OutputFactContext) -> ComplianceReviewResult:
        return ModelComplianceReviewer(self.model_for("reviewer")).review(candidate_reply, facts)


def section_facts(output: SubtaskOutput, strict: bool) -> OutputFactContext:
    raw = output.structured_facts
    # Only the specialist's server-side projection supplies evidence for this section.
    fields: dict[str, object] = {k: raw[k] for k in OutputFactContext.model_fields if k in raw}
    fields.setdefault("fsm_state", "INIT")
    fields["mutation_receipt"] = output.mutation_receipt
    fields["strict_mode"] = bool(
        strict or raw.get("strict_mode") or raw.get("injection_risk") in ("medium", "high")
    )
    verified = OutputFactContext.model_validate(fields)
    amounts = tuple(
        sorted(set(verified.extra_allowed_amounts_cents) | set(output.allowed_amounts_cents))
    )
    return verified.model_copy(update={"extra_allowed_amounts_cents": amounts})


class ResponseAggregator:
    def __init__(
        self,
        settings: Settings,
        model_for: ModelFor,
        *,
        reviewer_model: ChatModelProtocol | None = None,
    ) -> None:
        self.model_for = model_for
        reviewer = (
            _RoleReviewer(lambda _: reviewer_model)
            if reviewer_model is not None
            else (None if settings.llm_guard_model else _RoleReviewer(model_for))
        )
        self.guard = OutputComplianceGuard(settings, reviewer=reviewer)

    def render(
        self,
        outputs: Sequence[SubtaskOutput],
        *,
        notice: str,
        closing: str = "",
        strict: bool,
        templates_only: bool,
        session: Session,
        session_id: str,
    ) -> tuple[str, list[GuardrailDecision], dict[str, str]]:
        decisions: list[GuardrailDecision] = []
        rewrites = 0

        def regenerate(instruction: str, facts: OutputFactContext) -> AssistantReply:
            nonlocal rewrites
            rewrites += 1
            return (
                self.model_for("aggregator")
                .bind_tools(())
                .invoke(
                    [
                        ("system", "只输出安全的简短服务引导语，不添加业务事实、金额或结果。"),
                        ("user", instruction),
                    ]
                )
            )

        def checked(text: str, facts: OutputFactContext, fallback: str) -> str:
            outcome = self.guard.enforce(
                text,
                facts,
                fallback_reply=fallback,
                audit_session=session,
                session_id=session_id,
                regenerate=regenerate if rewrites == 0 else None,
                template_only=templates_only,
            )
            decisions.extend(outcome.decisions)
            return outcome.reply

        neutral = OutputFactContext(fsm_state="INIT", strict_mode=strict)
        blocks: list[str] = []
        reviewed: dict[str, str] = {}
        if notice or not outputs:
            blocks.append(checked(notice or _CLARIFY, neutral, _CLARIFY))
        for output in outputs:
            facts = section_facts(output, strict)
            body = _RETRY if output.status == "error" else output.draft_message
            title = f"【{_TITLES[output.domain]}】" if len(outputs) > 1 else ""
            section = checked(body, facts, _RETRY)
            reviewed[output.subtask_id] = section
            blocks.append(title + section)
        if closing:
            blocks.append(checked(closing, neutral, _CLARIFY))
        if len(outputs) > 1:
            intro = self.guard.check_template(
                "各项办理进展如下。", neutral, audit_session=session, session_id=session_id
            )
            decisions.extend(intro.decisions)
            blocks.insert(0, intro.reply)
        return "\n\n".join(blocks), decisions, reviewed
