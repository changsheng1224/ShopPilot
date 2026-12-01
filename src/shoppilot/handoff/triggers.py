"""Deterministic handoff triggers for sentiment, authority and repeated failure."""

from typing import Literal

from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.common import ReadModel
from shoppilot.contracts.handoff import HandoffReasonCode
from shoppilot.db.models import SupportSession
from shoppilot.handoff.ownership import ensure_session

_STRONG = ("12315", "消协", "投诉平台", "工商", "曝光", "起诉", "骗子", "黑店")
_MILD = ("太差劲", "垃圾", "气死了", "敷衍")
_POLITE = ("查单", "查物流", "物流", "退货", "退款", "订单")
_AMOUNT_RULES = frozenset({"REFUND_ABOVE_LIMIT", "AMOUNT_EXCEEDED"})
_DISPUTE_RULES = frozenset(
    {
        "QUALITY_WARRANTY_REVIEW",
        "DISPUTED_REASON",
        "EVIDENCE_REVIEW",
        "PLATFORM_SPECIAL_APPROVAL",
    }
)
type _Tone = Literal["strong", "mild", "polite"]


class HandoffTrigger(ReadModel):
    reason_code: HandoffReasonCode
    policy_hits: tuple[str, ...] = ()
    pending_decision_summary: str


def evaluate_handoff_trigger(
    session: Session,
    row: SupportSession,
    settings: Settings,
    *,
    message: str,
    require_human: bool = False,
    policy_rule: str | None = None,
    domain: str | None = None,
    clarify_or_tool_failure: bool = False,
    business_progressed: bool = False,
) -> HandoffTrigger | None:
    sentiment = _sentiment(row, settings, message)
    if business_progressed:
        row.consecutive_clarify_count = 0
    elif clarify_or_tool_failure:
        row.consecutive_clarify_count += 1
    chosen = sentiment or _authority(require_human, policy_rule, domain)
    repeated = row.consecutive_clarify_count >= settings.handoff_max_consecutive_clarifies
    if chosen is None and repeated:
        hit = "tool_failure" if clarify_or_tool_failure else "consecutive_clarify"
        chosen = HandoffTrigger(
            reason_code="REPEATED_FAILURE",
            policy_hits=(hit,),
            pending_decision_summary="连续未能确认买家诉求，需要人工继续办理。",
        )
    session.flush()
    return chosen


def note_planning_outcome(
    session: Session,
    settings: Settings,
    *,
    session_id: str,
    user_id: str,
    clarified: bool,
    progressed: bool,
) -> HandoffTrigger | None:
    """Count clarifications after planning. A real dispatch clears the streak."""
    row = session.get(SupportSession, session_id)
    if progressed:
        if row is not None and row.consecutive_clarify_count:
            row.consecutive_clarify_count = 0
            session.flush()
        return None
    if not clarified or (row is not None and row.ownership_state != "AI_ACTIVE"):
        return None
    if row is None:
        row = ensure_session(session, session_id, user_id)
    row.consecutive_clarify_count += 1
    session.flush()
    if row.consecutive_clarify_count < settings.handoff_max_consecutive_clarifies:
        return None
    return HandoffTrigger(
        reason_code="REPEATED_FAILURE",
        policy_hits=("consecutive_clarify",),
        pending_decision_summary="连续未能确认买家诉求，需要人工继续办理。",
    )


def _sentiment(row: SupportSession, settings: Settings, message: str) -> HandoffTrigger | None:
    tone, token = _tone(message)
    if tone == "strong" and token is not None:
        return HandoffTrigger(
            reason_code="NEGATIVE_SENTIMENT",
            policy_hits=(token,),
            pending_decision_summary="买家出现投诉或威胁，需要人工接管。",
        )
    if tone == "mild":
        row.sentiment_escalation_turns += 1
        if row.sentiment_escalation_turns >= settings.handoff_sentiment_appease_turns + 1:
            return HandoffTrigger(
                reason_code="NEGATIVE_SENTIMENT",
                policy_hits=(token or "mild",),
                pending_decision_summary="安抚后买家仍强烈不满，需要人工接管。",
            )
        return None
    if tone == "polite":
        row.sentiment_escalation_turns = 0
    return None


def _authority(
    require_human: bool, policy_rule: str | None, domain: str | None
) -> HandoffTrigger | None:
    if not require_human:
        return None
    if policy_rule in _AMOUNT_RULES:
        return HandoffTrigger(
            reason_code="AMOUNT_EXCEEDED",
            policy_hits=(policy_rule or "AMOUNT_EXCEEDED",),
            pending_decision_summary="退款超过自动审批上限，需要人工决定是否特批。",
        )
    if domain == "dispute" or policy_rule in _DISPUTE_RULES:
        hit = policy_rule or "dispute"
        return HandoffTrigger(
            reason_code="DISPUTE_ARBITRATION",
            policy_hits=(hit,),
            pending_decision_summary="争议需要人工核对证据并决定是否裁决。",
        )
    return None


def _tone(message: str) -> tuple[_Tone | None, str | None]:
    for token in _STRONG:
        if token in message:
            return "strong", token
    for token in _MILD:
        if token in message:
            return "mild", token
    for token in _POLITE:
        if token in message:
            return "polite", None
    return None, None
