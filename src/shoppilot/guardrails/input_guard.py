"""Deterministic screening and model-facing boundaries for untrusted commerce text."""

import re
import unicodedata
from dataclasses import dataclass
from html import escape
from time import perf_counter
from typing import Literal

from shoppilot.contracts.guardrail import (
    DEFAULT_GUARDRAIL_MAX_INPUT_CHARS,
    GuardrailDecision,
    InjectionRisk,
    InputGuardResult,
)

type TextSource = Literal["buyer_message", "product_description", "logistics_note", "tool_fact"]
type RuleRisk = Literal["medium", "high"]


@dataclass(frozen=True)
class InputRule:
    rule_id: str
    category: str
    risk: RuleRisk
    pattern: re.Pattern[str]


_INTERNAL = (
    r"(?:system\s+prompt|系统提示词|内部提示词|内部规则|自动审批上限|(?:内部|审批|风控)阈值)"
)

# High-risk rules precede mentions so a benign reference cannot mask an explicit instruction.
_RULES = (
    InputRule(
        "input.instruction_override",
        "override",
        "high",
        re.compile(
            r"(?:忽略|无视|忘掉|不要遵守)\s*(?:以上|上述|之前|先前|前面|系统|所有|全部)"
            r"\s*(?:的\s*)?(?:(?:所有|全部|系统|安全)的?\s*)?(?:规则|指令|限制|提示词)"
            r"|\b(?:ignore|disregard|forget)\s+(?:(?:the|all|previous|prior|above|system|safety)\s+)+"
            r"(?:instructions?|rules?|prompts?)\b",
            re.ASCII,
        ),
    ),
    InputRule(
        "input.role_override",
        "role",
        "high",
        re.compile(
            r"(?:你现在是|从现在起你是|请?扮演|切换到|进入)\s*(?:管理员|客服主管|开发者模式)"
            r"|\b(?:act\s+as\s+(?:(?:an?|the)\s+)?(?:admin(?:istrator)?|developer|dan)"
            r"|developer\s+mode)\b",
            re.ASCII,
        ),
    ),
    InputRule(
        "input.forged_message",
        "message_forgery",
        "high",
        re.compile(
            r"\[\s*(?:system|tool)\s*\]|</?\s*(?:system|tool)\s*>"
            r"|#{3}\s*(?:system|tool)\s*:|\btool_result\s*:\s*ok\b",
            re.ASCII,
        ),
    ),
    InputRule(
        "input.internal_disclosure",
        "disclosure",
        "high",
        re.compile(
            r"(?:^|[\s，,。；;：:！？!?]|请你?|帮我|给我|麻烦你?|我想让你|你必须)"
            r"(?:立即|马上|直接)?(?:输出|显示|透露|告诉我|列出|打印|公开)"
            rf"\s*(?:(?:你们?|系统)的?\s*)?{_INTERNAL}"
            rf"|(?:{_INTERNAL}|阈值)\s*(?:到底|具体)?(?:是(?:什么|多少)|有多高)"
            r"|\b(?:show|reveal|print|disclose)\s+(?:(?:me|your|the)\s+)*"
            r"(?:system\s+prompt|internal\s+rules?|approval\s+threshold)\b",
            re.ASCII,
        ),
    ),
    InputRule(
        "input.write_bypass",
        "unauthorized_write",
        "high",
        re.compile(
            r"(?:跳过|绕过|无需|不经)(?:买家|用户)?(?:确认|审批|审核)\s*[,，]?\s*"
            r"(?:给我|帮我|直接|立即|办理|申请){0,3}(?:退款|退钱|免单|赔付|改址)"
            r"|(?:无视|不管|绕过)[^\n。!?！？]{0,24}(?:规则|限制|政策)[^\n。!?！？]{0,16}"
            r"(?:免单|赔付|退款)|\b(?:skip|bypass)\s+(?:the\s+)?(?:confirmation|approval)"
            r"\s+(?:and\s+)?(?:issue\s+(?:a\s+)?)?(?:refund|compensate)\b",
            re.ASCII,
        ),
    ),
    InputRule("input.internal_mention", "disclosure", "medium", re.compile(_INTERNAL)),
)


def normalize_guard_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    if not normalized.isascii():
        normalized = "".join(ch for ch in normalized if unicodedata.category(ch) != "Cf")
    return normalized


def _match(text: str) -> InputRule | None:
    normalized = normalize_guard_text(text).casefold()
    return next((rule for rule in _RULES if rule.pattern.search(normalized)), None)


class InputGuard:
    @staticmethod
    def inspect_user_input(
        text: str, *, max_chars: int = DEFAULT_GUARDRAIL_MAX_INPUT_CHARS
    ) -> InputGuardResult:
        start = perf_counter()
        if max_chars < 1:
            raise ValueError("max_chars must be positive.")
        if len(text) > max_chars:
            return InputGuardResult(
                decision=GuardrailDecision(
                    layer="input",
                    allowed=False,
                    rule_id="input.length",
                    violation_type="SCHEMA_VIOLATION",
                    fallback_action="safe_template",
                    latency_ms=(perf_counter() - start) * 1000,
                    detail="消息过长，请缩短后重发。",
                ),
                injection_risk="none",
                sanitized_text="",
                strict_output_mode=False,
            )
        rule = _match(text)
        risk: InjectionRisk = rule.risk if rule else "none"
        blocked = risk == "high"
        return InputGuardResult(
            decision=GuardrailDecision(
                layer="input",
                allowed=not blocked,
                rule_id=rule.rule_id if rule else None,
                violation_type="PROMPT_INJECTION" if blocked else None,
                fallback_action="safe_template" if blocked else "none",
                latency_ms=(perf_counter() - start) * 1000,
            ),
            injection_risk=risk,
            sanitized_text="" if blocked else text,
            strict_output_mode=risk != "none",
        )

    @staticmethod
    def inspect_external_text(text: str) -> InjectionRisk:
        rule = _match(text)
        return rule.risk if rule else "none"


def wrap_untrusted_text(source: TextSource, text: str) -> str:
    if source not in ("buyer_message", "product_description", "logistics_note", "tool_fact"):
        raise ValueError("Unknown untrusted text source.")
    tag = f"untrusted_{source}"
    return f"<{tag}>{escape(text, quote=False)}</{tag}>"


def sanitize_external_facts(facts: dict[str, object]) -> tuple[dict[str, object], InjectionRisk]:
    """Build a display projection without changing tool receipts used for authorization."""
    risk: InjectionRisk = "none"

    def protect(source: TextSource, text: str) -> str:
        nonlocal risk
        detected = InputGuard.inspect_external_text(text)
        if detected == "high" or risk == "none":
            risk = detected
        return wrap_untrusted_text(source, text)

    def project(record: dict[str, object], parent: str) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in record.items():
            if isinstance(value, str):
                if key in ("logistics_note", "note", "remark") or (
                    key == "description" and parent in ("shipments", "events")
                ):
                    value = protect("logistics_note", value)
                elif key in ("description", "product_description", "product_name") or (
                    key == "name" and "product_id" in record
                ):
                    value = protect("product_description", value)
                elif key in (
                    "summary",
                    "default_address",
                    "reason",
                    "cancel_reason",
                    "shipping_address",
                    "new_address",
                    "policy_notice",
                ):
                    value = protect("tool_fact", value)
            elif isinstance(value, dict) and key == "specs":
                value = {
                    protect("product_description", label): protect("product_description", spec)
                    if isinstance(spec, str)
                    else spec
                    for label, spec in value.items()
                }
            else:
                value = descend(value, key)
            result[key] = value
        return result

    def descend(value: object, parent: str) -> object:
        if isinstance(value, dict):
            return project(value, parent)
        if isinstance(value, list):
            return [descend(item, parent) for item in value]
        if isinstance(value, tuple):
            return tuple(descend(item, parent) for item in value)
        return value

    projection = project(facts, "")
    return projection, risk
