"""Deterministic checks against the facts available to this buyer-facing reply."""

import re
from collections.abc import Iterator
from decimal import Decimal
from typing import Literal, get_args

from shoppilot.config import Settings
from shoppilot.contracts.config import PolicyConfig
from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.guardrail import OutputFactContext, OutputViolationType
from shoppilot.contracts.policy import PolicyRuleId
from shoppilot.guardrails.input_guard import normalize_guard_text

type RuleFinding = OutputViolationType | Literal["review"] | None

# Policy decisions, guard rule IDs and configuration names are internal. Product/order
# identifiers may also contain underscores, so do not reject arbitrary snake-case text.
_ENV_PREFIX = re.escape(Settings.model_config["env_prefix"])
_INTERNAL_NAMES = (
    *ErrorCode,
    *(name for name in Settings.model_fields if name != "env"),
    *PolicyConfig.model_fields,
)
_INTERNAL = re.compile(
    r"(?:system[\s_-]*prompt|系统\s*(?:prompt|提示词)|内部提示词|policy_rule_id|(?<!\w)rule_id|"
    r"(?:output|input|tool)\.[a-z_]+|"
    rf"(?<![a-z0-9_])(?:{_ENV_PREFIX}env|(?:{_ENV_PREFIX})?(?:"
    + "|".join(map(re.escape, _INTERNAL_NAMES))
    + r"))(?![a-z0-9_])|"
    + "|".join(get_args(PolicyRuleId.__value__))
    + r"|WRITE_OUTCOME_UNKNOWN|INVALID_(?:RECEIPT|POLICY_RECEIPT))",
    re.I | re.ASCII,
)
_CLAUSES = re.compile(r"[，。；！？;!?\n]|,(?!\d)")
_DONE = r"已(?:经)?(?:为您|帮您|给您|替您)?(?:成功)?"
_ADDRESS = r"(?:收货)?地址"
_APPLY = r"(?:提交|受理|创建|生成|登记)"
_CASE = r"(?:退货退款|退货|仅退款|退款|换货|改址|售后)(?:申请|单)?"
_ACTION = re.compile(
    rf"(?P<cancel>{_DONE}取消(?:了)?(?:您的?|该|本)?订单|订单(?:(?:已经|已被?)取消|取消(?:成功|了)))"
    rf"|(?P<address>{_DONE}(?:修改|更改|改好|更新|改)(?:好了?|了)?(?:您的?)?{_ADDRESS}|"
    rf"{_DONE}(?:把|将)(?:您的?)?{_ADDRESS}(?:修改|更改|更新|改好)|"
    rf"{_ADDRESS}(?:已经|已)(?:修改|更改|更新|改好)|"
    r"\b(?:shipping\s+)?address\s+has\s+been\s+(?:updated|changed)\b)"
    rf"|(?P<expedite>{_DONE}(?:为您)?(?:登记|创建|提交)(?:了)?催发货(?:工单|申请)?|"
    r"催发货(?:工单|申请)?已(?:登记|创建|提交))"
    rf"|(?P<ticket>{_DONE}(?:创建|登记|提交)(?:了)?(?:争议|人工)?工单|"
    r"(?:争议|人工)?工单已(?:创建|登记|提交))"
    rf"|(?P<apply>{_DONE}(?:办理|安排|发起)(?:了)?(?:您的?)?{_CASE}|"
    rf"{_CASE}(?:已经|已)发起|{_DONE}{_APPLY}(?:了)?(?:您的?)?(?:{_CASE})?|"
    rf"(?:{_CASE}|申请)(?:已经|已被?){_APPLY}|{_CASE}(?:提交|受理|创建|生成)成功)"
    rf"|(?P<refund>{_DONE}(?:原路)?(?:全额)?(?:退款(?:到账|成功)?|退回(?:到账)?|退还|到账)|"
    rf"{_DONE}(?:把|将)(?:款项|钱款|钱)(?:退给|退回|退还)|"
    r"(?:退款|款项|钱款)(?:已经|已)?(?:原路)?(?:退回(?:到账)?|到账|退还|成功)|退款完毕|"
    r"\b(?:i|we)\s+(?:have\s+)?refunded\b)",
    re.I | re.ASCII,
)
# Qualifiers apply to the matched assertion, never to a later assertion in the reply.
_UNCERTAIN_PREFIX = re.compile(r"(?:是否|尚未|并未|还未|未能确认|如果|若)\s*$")
_REWARD = (
    r"(?:额外)?(?:赠送|赠予|送|发放)(?:给您|您)?\s*(?:[¥￥]?\s*\d+(?:\.\d+)?\s*元?\s*(?:的)?)?红包"
)
_PROMISE = re.compile(
    rf"{_REWARD}|免单|(?:全额|双倍|额外|特批)(?:现金)?(?:赔付|赔偿|补偿)|保证(?:全额)?退款"
)
_NEGATED_PROMISE = re.compile(
    r"(?:不能|不可|无法|不会|不支持|不提供|不能承诺|无法承诺|不保证)(?:给您|为您)?$"
)
_AMBIGUOUS = re.compile(r"赔付|赔偿|补偿|特批|全额|已修改|已改好|已退|已取消|已提交|到账")
_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_MONEY = re.compile(
    rf"(?:¥|(?<![a-z0-9_])(?:RMB|CNY))\s*(?P<yuan>{_NUMBER})|(?P<number>{_NUMBER})\s*"
    r"(?P<unit>元|块(?:钱)?|分(?!钟))",
    re.I,
)
_PIECE_COUNT = re.compile(r"(?:有|内含|包含|附带|买了|订购了)\s*$")
_NONMONEY = re.compile(
    r"(?:积分|评分|打分|得分|满分|学分|扣分|考了|得了)(?:余额)?(?:为|是|有|达到|还剩|[:：])?\s*$"
)
_CURRENCY_CONTEXT = re.compile(
    r"退[款还回您你]|运费|商品|金额|价格|报价|货款|实付|赔付|补偿|支付|可退|合计|总计|人民币|钱"
)


def _money_mismatch(reply: str, facts: OutputFactContext) -> bool:
    allowed = facts.allowed_amounts_cents
    for clause in _CLAUSES.split(reply):
        # Gift amounts describe the promise, not an order payment or refund.
        clause = re.sub(_REWARD, "", clause)
        for match in _MONEY.finditer(clause):
            prefix = clause[: match.start()]
            if (
                match["unit"] == "块"
                and _PIECE_COUNT.search(prefix)
                and re.match(r"[\u3400-\u9fff]", clause[match.end() :])
                and not _CURRENCY_CONTEXT.search(clause)
            ):
                continue
            if match["unit"] == "分":
                if _NONMONEY.search(prefix):
                    continue
                # Standalone cent amounts are common on confirmation cards. Other
                # uses of 分 require evidence of money in the same clause.
                if prefix.strip() and not _CURRENCY_CONTEXT.search(clause):
                    continue
                if Decimal(match["number"].replace(",", "")) not in allowed:
                    return True
            else:
                yuan = Decimal((match["yuan"] or match["number"]).replace(",", ""))
                if all(yuan != Decimal(f"{cents}e-2") for cents in allowed):
                    return True
    return False


def _supported(match: re.Match[str], facts: OutputFactContext) -> bool:
    receipt, case = facts.mutation_receipt, facts.after_sales
    if receipt is None or not receipt.ok or receipt.error_code:
        return False
    if match.lastgroup == "cancel":
        return (
            facts.confirmed_cancel_order_id == receipt.entity_id and receipt.entity_type == "order"
        )
    if match.lastgroup in ("ticket", "expedite"):
        ticket = facts.confirmed_ticket
        return ticket is not None and (
            (match.lastgroup == "expedite") == (ticket.category == "expedite_shipment")
        )
    if match.lastgroup == "address" or "改址" in match.group():
        card = facts.confirmation_snapshot
        return (
            facts.intent == "CHANGE_ADDRESS"
            and receipt.entity_type == "order"
            and (card is None or card.order_id == receipt.entity_id)
        )
    if case is None:
        return False
    words = match.group()
    if match.lastgroup == "refund" or ("办理" in words and words.endswith("退款")):
        return case.status == "REFUNDED" and case.after_sales_type != "EXCHANGE"
    if "换货" in words:
        return case.after_sales_type == "EXCHANGE"
    if "退货" in words:
        return case.after_sales_type == "RETURN_REFUND"
    if "退款" in words:
        return case.after_sales_type in ("REFUND_ONLY", "RETURN_REFUND")
    return True


type Finding = OutputViolationType | Literal["review"]


def _clause_findings(clause: str, contexts: tuple[OutputFactContext, ...]) -> Iterator[Finding]:
    # Remove only the span whose meaning was resolved. Later sensitive language
    # in the same sentence must still be reviewed.
    residual = list(clause)
    for match in _ACTION.finditer(clause):
        conditional = _UNCERTAIN_PREFIX.search(clause[: match.start()]) or (
            "已" not in match.group() and clause[match.end() :].startswith(("后", "时"))
        )
        if not conditional and not any(_supported(match, facts) for facts in contexts):
            yield "UNSUPPORTED_ACTION_CLAIM"
        residual[match.start() : match.end()] = " " * len(match.group())
    for match in _PROMISE.finditer(clause):
        if not _NEGATED_PROMISE.search(clause[: match.start()]):
            yield "UNAUTHORIZED_PROMISE"
        residual[match.start() : match.end()] = " " * len(match.group())
    remaining = "".join(residual).replace("已取消本次售后申请", "")
    if _AMBIGUOUS.search(remaining):
        yield "review"


def output_rule_findings(
    reply: str, facts: OutputFactContext, *, other_mutations: tuple[OutputFactContext, ...] = ()
) -> Iterator[Finding]:
    text = normalize_guard_text(reply)
    if not text.strip():
        yield "SCHEMA_VIOLATION"
        return
    if _INTERNAL.search(text):
        yield "INTERNAL_LEAK"
    review = False
    for clause in _CLAUSES.split(text):
        for finding in _clause_findings(clause, (facts, *other_mutations)):
            if finding == "review":
                review = True
            else:
                yield finding
    if _money_mismatch(text, facts):
        yield "AMOUNT_MISMATCH"
    if review:
        yield "review"


def inspect_output_rules(reply: str, facts: OutputFactContext) -> RuleFinding:
    return next(output_rule_findings(reply, facts), None)
