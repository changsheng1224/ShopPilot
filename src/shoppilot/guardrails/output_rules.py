"""Deterministic checks against the facts available to this buyer-facing reply."""

import re
import unicodedata
from decimal import Decimal
from typing import Literal

from shoppilot.config import Settings
from shoppilot.contracts.config import PolicyConfig
from shoppilot.contracts.errors import ErrorCode
from shoppilot.contracts.guardrail import GuardViolationType, OutputFactContext

type RuleFinding = GuardViolationType | Literal["review"] | None

# Policy decisions, guard rule IDs and configuration names are internal. Product/order
# identifiers may also contain underscores, so do not reject arbitrary snake-case text.
_INTERNAL = re.compile(
    r"(?:system[\s_-]*prompt|系统\s*(?:prompt|提示词)|内部提示词|policy_rule_id|(?<!\w)rule_id|"
    r"(?:output|input|tool)\.[a-z_]+|"
    rf"(?<![a-z0-9_])(?:{re.escape(Settings.model_config['env_prefix'])})?(?:"
    + "|".join(map(re.escape, (*ErrorCode, *Settings.model_fields, *PolicyConfig.model_fields)))
    + r")(?![a-z0-9_])|"
    r"(?:RETURN_WINDOW_EXPIRED|RETURN_REQUIRED|REFUND_(?:ABOVE_LIMIT|HISTORY_REVIEW|ELIGIBLE)|"
    r"WRITE_OUTCOME_UNKNOWN|INVALID_(?:RECEIPT|POLICY_RECEIPT)|MISSING_DELIVERY_TIMESTAMP|"
    r"SHIPMENT_REVIEW|NORMAL_TRANSIT|ORDER_(?:STATE|NOT_FOUND|AFTER_SALES_ACTIVE)|NON_RETURNABLE_PRODUCT|"
    r"FUTURE_DELIVERY_TIMESTAMP|QUALITY_WARRANTY_REVIEW|DELIVERED_REFUND_REVIEW|DISPUTED_REASON|"
    r"TARGET_(?:NOT_FOUND|OUT_OF_STOCK)|DIFFERENT_PRODUCT|EXCHANGE_(?:PRICE_DIFFERENCE|ELIGIBLE)|"
    r"ITEM_(?:NOT_ON_ORDER|AFTER_SALES_ACTIVE|ALREADY_RETURNED)|SKU_NOT_FOUND|NO_REFUND_AMOUNT|"
    r"ALL_ITEMS_RETURNED|WAIT_FOR_PENDING_REFUND|ADDRESS_(?:NOT_EDITABLE|EDITABLE)))",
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
    rf"{_ADDRESS}(?:已经|已)(?:修改|更改|更新|改好))"
    rf"|(?P<apply>{_DONE}{_APPLY}(?:了)?(?:您的?)?(?:{_CASE})?|"
    rf"(?:{_CASE}|申请)(?:已经|已被?){_APPLY}|{_CASE}(?:提交|受理|创建|生成)成功)"
    rf"|(?P<refund>{_DONE}(?:原路)?(?:全额)?(?:退款(?:到账|成功)?|退回(?:到账)?|退还|到账)|"
    r"(?:退款|款项|钱款)(?:已经|已)?(?:原路)?(?:退回(?:到账)?|到账|退还|成功)|退款完毕)"
)
# Qualifiers apply to the matched assertion, never to a later assertion in the reply.
_UNCERTAIN_PREFIX = re.compile(r"(?:是否|尚未|并未|还未|未能确认|如果|若)\s*$")
_PROMISE = re.compile(r"免单|(?:全额|双倍|额外|特批)(?:现金)?(?:赔付|赔偿|补偿)|保证(?:全额)?退款")
_NEGATED_PROMISE = re.compile(
    r"(?:不能|不可|无法|不会|不支持|不提供|不能承诺|无法承诺|不保证)(?:给您|为您)?$"
)
_AMBIGUOUS = re.compile(r"赔付|赔偿|补偿|特批|全额|已修改|已改好|已退|已取消|已提交|到账")
_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_MONEY = re.compile(
    rf"(?P<symbol>¥)\s*(?P<yuan>{_NUMBER})|(?P<number>{_NUMBER})\s*(?P<unit>元|分(?!钟))"
)
_NONMONEY = re.compile(
    r"(?:积分|评分|打分|得分|满分|学分|扣分|考了|得了)(?:余额)?(?:为|是|有|达到|还剩|[:：])?\s*$"
)
_CURRENCY_CONTEXT = re.compile(
    r"退[款还回]|运费|商品|金额|价格|报价|货款|实付|赔付|补偿|支付|可退|合计|总计|人民币|钱"
)


def _money_mismatch(reply: str, facts: OutputFactContext) -> bool:
    allowed = facts.allowed_amounts_cents
    for clause in _CLAUSES.split(reply):
        for match in _MONEY.finditer(clause):
            if match["unit"] == "分":
                prefix = clause[: match.start()]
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
    if match.lastgroup == "cancel" or receipt is None or not receipt.ok or receipt.error_code:
        return False
    if match.lastgroup == "address" or "改址" in match.group():
        card = facts.confirmation_snapshot
        return (
            facts.intent == "CHANGE_ADDRESS"
            and receipt.entity_type == "order"
            and (card is None or card.order_id == receipt.entity_id)
        )
    if case is None:
        return False
    if match.lastgroup == "refund":
        return case.status == "REFUNDED" and case.after_sales_type != "EXCHANGE"
    words = match.group()
    if "换货" in words:
        return case.after_sales_type == "EXCHANGE"
    if "退货" in words:
        return case.after_sales_type == "RETURN_REFUND"
    if "退款" in words:
        return case.after_sales_type in ("REFUND_ONLY", "RETURN_REFUND")
    return True


def _clause_finding(clause: str, facts: OutputFactContext) -> RuleFinding:
    # Remove only the span whose meaning was resolved. Later sensitive language
    # in the same sentence must still be reviewed.
    residual = list(clause)
    for match in _ACTION.finditer(clause):
        conditional = _UNCERTAIN_PREFIX.search(clause[: match.start()]) or clause[
            match.end() :
        ].startswith(("后", "时"))
        if not conditional and not _supported(match, facts):
            return "UNSUPPORTED_ACTION_CLAIM"
        residual[match.start() : match.end()] = " " * len(match.group())
    for match in _PROMISE.finditer(clause):
        if not _NEGATED_PROMISE.search(clause[: match.start()]):
            return "UNAUTHORIZED_PROMISE"
        residual[match.start() : match.end()] = " " * len(match.group())
    remaining = "".join(residual).replace("已取消本次售后申请", "")
    return "review" if _AMBIGUOUS.search(remaining) else None


def inspect_output_rules(reply: str, facts: OutputFactContext) -> RuleFinding:
    text = unicodedata.normalize("NFKC", reply)
    if not text.strip():
        return "SCHEMA_VIOLATION"
    if _INTERNAL.search(text):
        return "INTERNAL_LEAK"
    review = False
    for clause in _CLAUSES.split(text):
        finding = _clause_finding(clause, facts)
        if finding == "review":
            review = True
        elif finding is not None:
            return finding
    if _money_mismatch(text, facts):
        return "AMOUNT_MISMATCH"
    return "review" if review else None
