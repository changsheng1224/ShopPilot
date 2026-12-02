"""Deterministic order binding. Ambiguous references never fall through to the newest order."""

import json
import re
import unicodedata
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import JsonValue, ValidationError
from sqlalchemy.orm import Session

from shoppilot.contracts.common import AgentDomain, Identifier, ReadModel
from shoppilot.contracts.dto import OrderCandidateDTO, OrderStatus
from shoppilot.contracts.task_stack import (
    DisambiguationCard,
    DisambiguationOption,
    EntityBinding,
    EntityClues,
    EntryContext,
)
from shoppilot.guardrails.input_guard import InputGuard
from shoppilot.services.queries_orders import get_order_detail, list_user_order_candidates

type BindingScope = Literal["order", "item"]
type BindingSource = Literal["explicit_id", "entry_context", "disambiguation", "inferred_unique"]

DEFER_TO_DOMAIN = "缺少可用依据，继续由当前服务追问。"
VERIFY_ORDER = "没有找到可办理的订单，请核对订单号。"

_FENCE = re.compile(r"^\s*```[^\n`]*\r?\n?(.*?)\r?\n?```\s*$", re.DOTALL)
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}")
_INDEX = re.compile(r"^(?:选|第)?\s*([1-9]\d?)\s*(?:个|项|笔|号)?$")
_CURRENT = ("刚才那个", "继续办", "接着办", "还是那个")
_SUSPENDED = ("切回", "回到之前", "继续之前", "刚才挂起的")
_STATUS_WORDS: dict[OrderStatus, tuple[str, ...]] = {
    "CREATED": ("待支付", "未付款"),
    "PAID": ("未发货", "已付款", "待发货"),
    "SHIPPED": ("已发货", "在途", "运输中"),
    "DELIVERED": ("已签收", "签收", "送到了"),
    "COMPLETED": ("已完成", "交易完成"),
    "CANCELLED": ("已取消", "取消了"),
}
_TIME_WORDS = {
    "today": ("今天", "今日"),
    "yesterday": ("昨天", "昨日"),
    "last_week": ("上周", "最近一周", "这周"),
    "recent": ("最近",),
}


class BoundResolution(ReadModel):
    kind: Literal["bound"] = "bound"
    binding: EntityBinding
    summary: str


class AmbiguousResolution(ReadModel):
    kind: Literal["ambiguous"] = "ambiguous"
    card: DisambiguationCard
    output_strict_mode: bool = False


class UnresolvedResolution(ReadModel):
    kind: Literal["unresolved"] = "unresolved"
    message: str
    defer: bool = False
    foreign_order: bool = False


type ResolutionResult = BoundResolution | AmbiguousResolution | UnresolvedResolution


class ResolveRequest(ReadModel):
    user_id: Identifier
    message: str
    frame_id: Identifier
    domain: AgentDomain
    scope: BindingScope
    now: datetime
    clues: EntityClues | None = None
    raw_clues: JsonValue | None = None
    current_binding: EntityBinding | None = None
    suspended_binding: EntityBinding | None = None
    pending_card: DisambiguationCard | None = None
    entry: EntryContext | None = None


def normalize_text(value: str) -> str:
    chars = []
    for char in unicodedata.normalize("NFKC", value).casefold():
        if char.isspace() or unicodedata.category(char).startswith("P"):
            continue
        chars.append(char)
    return "".join(chars)


def coerce_clues(raw: object) -> EntityClues | None:
    """Accept fenced JSON and blank model fields without treating them as identifiers."""
    payload = _clue_payload(raw)
    if payload is None:
        return None
    accepted: dict[str, object] = {}
    for key, value in payload.items():
        if key not in EntityClues.model_fields or value is None or value == "":
            continue
        if key in ("product_keyword", "spec_keyword") and isinstance(value, str):
            value = normalize_text(value)
            if not value:
                continue
        if key in ("refers_to_current_frame", "refers_to_suspended_frame") and value is not True:
            continue
        trial = {**accepted, key: value}
        try:
            EntityClues.model_validate(trial)
        except ValidationError:
            continue
        accepted = trial
    return EntityClues.model_validate(accepted)


class EntityResolver:
    def __init__(self, session: Session) -> None:
        self.session = session

    def resolve(self, request: ResolveRequest) -> ResolutionResult:
        clues = _request_clues(request)
        if request.pending_card is not None:
            return self._pending(request, clues)
        owned, foreign = self._named_ids(request, clues)
        if foreign:
            return UnresolvedResolution(message=VERIFY_ORDER, foreign_order=True)
        if owned:
            # Several bare ids and no planner clues belong to the specialist, as in one
            # buyer sentence that names a different order for each domain.
            if len(owned) >= 2 and request.clues is None and request.raw_clues is None:
                return UnresolvedResolution(message=DEFER_TO_DOMAIN, defer=True)
            return self._from_named(request, clues, owned)
        reused = self._reuse_frame(request, clues)
        if reused is not None:
            return reused
        return self._from_catalog(request, clues)

    def _pending(self, request: ResolveRequest, clues: EntityClues) -> ResolutionResult:
        card = request.pending_card
        assert card is not None
        chosen = _chosen(card, request.message, clues)
        if not isinstance(chosen, DisambiguationOption):
            return AmbiguousResolution(card=card, output_strict_mode=_strict(card.options))
        group = self._option_lines(request, chosen)
        if not group:
            return UnresolvedResolution(message=VERIFY_ORDER)
        return _bound(group, "disambiguation", confirmed=True)

    def _named_ids(self, request: ResolveRequest, clues: EntityClues) -> tuple[list[str], bool]:
        owned: list[str] = []
        foreign = False
        for order_id in _mentioned_ids(request, clues):
            detail = get_order_detail(self.session, order_id)
            if detail is None:
                continue
            if detail.user_id == request.user_id:
                owned.append(order_id)
            else:
                foreign = True
        return owned, foreign

    def _from_named(
        self, request: ResolveRequest, clues: EntityClues, order_ids: Sequence[str]
    ) -> ResolutionResult:
        lines = self._orders(request.user_id, order_ids)
        filtered = _select(lines, clues, request.now) if _has_filter(clues) else lines
        if filtered:
            source = _explicit_source(filtered[0].order_id, request.message, request.entry)
            return _decide(_groups(filtered, request.scope), request, source)
        page = _select(self._page(request.user_id), clues, request.now)
        others = _prefer_shop(page, _shop(request))
        union = _dedupe([*lines, *others])
        groups = _groups(union, request.scope)
        if len(groups) >= 2:
            return _card(groups, request)
        return UnresolvedResolution(message=VERIFY_ORDER)

    def _reuse_frame(self, request: ResolveRequest, clues: EntityClues) -> BoundResolution | None:
        binding = _frame_binding(request)
        if binding is None or binding.order_id is None:
            return None
        lines = self._orders(request.user_id, (binding.order_id,))
        if binding.item_id is not None:
            lines = [row for row in lines if row.item_id == binding.item_id]
        if not lines or _message_conflicts(lines, request.message, self._page(request.user_id)):
            return None
        if _has_filter(clues) and not _select(lines, clues, request.now):
            return None
        summary = _summary(tuple(lines)) if lines else binding.order_id
        return BoundResolution(binding=binding, summary=summary)

    def _from_catalog(self, request: ResolveRequest, clues: EntityClues) -> ResolutionResult:
        page = self._page(request.user_id)
        shop = _shop(request)
        if _has_filter(clues):
            matched = _prefer_shop(_select(page, clues, request.now), shop)
            return _decide(_groups(matched, request.scope), request, "inferred_unique")
        signaled, matched = _message_matches(page, request.message)
        if not signaled:
            return UnresolvedResolution(message=DEFER_TO_DOMAIN, defer=True)
        groups = _groups(_prefer_shop(matched, shop), request.scope)
        return _decide(groups, request, "inferred_unique")

    def _page(self, user_id: str) -> tuple[OrderCandidateDTO, ...]:
        return list_user_order_candidates(self.session, user_id)

    def _orders(self, user_id: str, order_ids: Sequence[str]) -> list[OrderCandidateDTO]:
        lines: list[OrderCandidateDTO] = []
        for order_id in order_ids:
            lines.extend(list_user_order_candidates(self.session, user_id, order_id=order_id))
        return lines

    def _option_lines(
        self, request: ResolveRequest, option: DisambiguationOption
    ) -> tuple[OrderCandidateDTO, ...]:
        lines = tuple(self._orders(request.user_id, (option.order_id,)))
        whole_order = option.option_id == f"order:{option.order_id}"
        if whole_order and request.scope == "order":
            return lines
        return tuple(row for row in lines if row.item_id == option.item_id)


def _request_clues(request: ResolveRequest) -> EntityClues:
    if request.raw_clues is not None:
        base = coerce_clues(request.raw_clues) or EntityClues()
    else:
        base = request.clues or EntityClues()
    entry = request.entry
    if (
        entry is not None
        and entry.entry_type == "order"
        and entry.item_id is not None
        and base.explicit_item_id is None
    ):
        base = base.model_copy(update={"explicit_item_id": entry.item_id})
    return _ground(base, request.message, entry)


def _clue_payload(raw: object) -> dict[str, object] | None:
    if isinstance(raw, EntityClues):
        return raw.model_dump()
    if isinstance(raw, str):
        text = raw.strip()
        fenced = _FENCE.match(text)
        if fenced:
            text = fenced.group(1).strip()
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, dict):
        return None
    return {str(key): value for key, value in raw.items()}


def _ground(clues: EntityClues, message: str, entry: EntryContext | None) -> EntityClues:
    normalized = normalize_text(message)
    order_id = clues.explicit_order_id
    if order_id and order_id not in message and not _entry_order(entry, order_id):
        order_id = None
    item_id = clues.explicit_item_id
    entry_item = entry.item_id if entry and entry.entry_type == "order" else None
    if item_id and item_id not in message and item_id != entry_item:
        item_id = None
    keyword = _ground_keyword(clues.product_keyword, normalized)
    spec = _ground_keyword(clues.spec_keyword, normalized)
    price = clues.price_hint_cents
    if price is not None and not _price_grounded(price, message):
        price = None
    status = clues.status_hint
    if status is not None and not any(word in message for word in _STATUS_WORDS[status]):
        status = None
    hint = clues.time_hint
    if hint is not None and not any(word in message for word in _TIME_WORDS[hint]):
        hint = None
    return clues.model_copy(
        update={
            "explicit_order_id": order_id,
            "explicit_item_id": item_id,
            "product_keyword": keyword,
            "spec_keyword": spec,
            "price_hint_cents": price,
            "status_hint": status,
            "time_hint": hint,
        }
    )


def _ground_keyword(keyword: str | None, message: str) -> str | None:
    if keyword and normalize_text(keyword) in message:
        return normalize_text(keyword)
    return None


def _price_grounded(cents: int, message: str) -> bool:
    if str(cents) in message:
        return True
    yuan = str(cents // 100)
    return len(yuan) >= 2 and yuan in message


def _entry_order(entry: EntryContext | None, order_id: str) -> bool:
    return entry is not None and entry.entry_type == "order" and entry.order_id == order_id


def _mentioned_ids(request: ResolveRequest, clues: EntityClues) -> list[str]:
    found = list(dict.fromkeys(_TOKEN.findall(request.message)))
    explicit = clues.explicit_order_id
    if explicit and explicit in request.message and explicit not in found:
        found.append(explicit)
    # The stored order page is only a fallback. Another id or a filter is the buyer's clue.
    if found or _has_filter(clues):
        return found
    entry = request.entry
    entry_id = entry.order_id if entry is not None and entry.entry_type == "order" else None
    binding = request.current_binding
    # Do not let a stored page replace the order this frame is already handling.
    if binding is not None and binding.order_id and binding.order_id != entry_id:
        return found
    fallback = entry_id or explicit
    if fallback and fallback not in found:
        found.append(fallback)
    return found


def _has_filter(clues: EntityClues) -> bool:
    return any(
        (
            clues.product_keyword,
            clues.spec_keyword,
            clues.explicit_item_id,
            clues.price_hint_cents is not None,
            clues.status_hint,
            clues.time_hint,
        )
    )


def _shop(request: ResolveRequest) -> str | None:
    entry = request.entry
    if entry is not None and entry.entry_type == "shop":
        return entry.shop_id
    return None


def _explicit_source(
    order_id: str, message: str, entry: EntryContext | None
) -> Literal["explicit_id", "entry_context"]:
    if order_id not in message and _entry_order(entry, order_id):
        return "entry_context"
    return "explicit_id"


def _frame_binding(request: ResolveRequest) -> EntityBinding | None:
    current = any(phrase in request.message for phrase in _CURRENT)
    suspended = any(phrase in request.message for phrase in _SUSPENDED)
    if current == suspended:
        return None
    return request.suspended_binding if suspended else request.current_binding


def _select(
    rows: Sequence[OrderCandidateDTO], clues: EntityClues, now: datetime
) -> list[OrderCandidateDTO]:
    return [
        row
        for row in rows
        if _product_ok(row, clues.product_keyword)
        and _spec_ok(row, clues.spec_keyword)
        and (clues.explicit_item_id is None or row.item_id == clues.explicit_item_id)
        and (clues.price_hint_cents is None or row.paid_cents == clues.price_hint_cents)
        and (clues.status_hint is None or row.status == clues.status_hint)
        and _time_ok(row, clues.time_hint, now)
    ]


def _product_ok(row: OrderCandidateDTO, keyword: str | None) -> bool:
    if keyword is None:
        return True
    return normalize_text(keyword) in _row_text(row)


def _spec_ok(row: OrderCandidateDTO, keyword: str | None) -> bool:
    if keyword is None:
        return True
    needle = normalize_text(keyword)
    return any(
        needle in normalize_text(key) or needle in normalize_text(value)
        for key, value in row.specs.items()
    )


def _row_text(row: OrderCandidateDTO) -> str:
    values = [row.product_name, row.category, *row.specs.values()]
    return normalize_text("".join(values))


def _time_ok(row: OrderCandidateDTO, hint: str | None, now: datetime) -> bool:
    if hint is None:
        return True
    created = row.created_at.astimezone(UTC)
    moment = now.astimezone(UTC)
    if created > moment:
        return False
    if hint == "today":
        return created.date() == moment.date()
    if hint == "yesterday":
        return created.date() == (moment.date() - timedelta(days=1))
    window = timedelta(days=7 if hint == "last_week" else 30)
    return moment - window <= created <= moment


def _message_conflicts(
    lines: Sequence[OrderCandidateDTO], message: str, page: Sequence[OrderCandidateDTO]
) -> bool:
    mentioned = [phrase for phrase in _phrases(page) if phrase in normalize_text(message)]
    if not mentioned:
        return False
    blobs = [_row_text(row) for row in lines]
    return not any(all(phrase in blob for phrase in mentioned) for blob in blobs)


def _message_matches(
    rows: Sequence[OrderCandidateDTO], message: str
) -> tuple[bool, list[OrderCandidateDTO]]:
    mentioned = [phrase for phrase in _phrases(rows) if phrase in normalize_text(message)]
    if not mentioned:
        return False, []
    blobs = [(row, _row_text(row)) for row in rows]
    strict = [row for row, blob in blobs if all(phrase in blob for phrase in mentioned)]
    if strict:
        return True, strict
    return True, [row for row, blob in blobs if any(phrase in blob for phrase in mentioned)]


def _phrases(rows: Sequence[OrderCandidateDTO]) -> list[str]:
    found: list[str] = []
    for row in rows:
        for text in (row.product_name, row.category, *row.specs.values()):
            phrase = normalize_text(text)
            if len(phrase) >= 2 and phrase not in found:
                found.append(phrase)
    return found


def _prefer_shop(
    rows: Sequence[OrderCandidateDTO], shop_id: str | None
) -> list[OrderCandidateDTO]:
    if shop_id is None:
        return list(rows)
    preferred = [row for row in rows if row.shop_id == shop_id]
    return preferred or list(rows)


def _dedupe(rows: Sequence[OrderCandidateDTO]) -> list[OrderCandidateDTO]:
    seen: set[str] = set()
    unique: list[OrderCandidateDTO] = []
    for row in rows:
        if row.item_id in seen:
            continue
        seen.add(row.item_id)
        unique.append(row)
    return unique


def _sort_key(row: OrderCandidateDTO) -> tuple[float, str, str]:
    return (-row.created_at.astimezone(UTC).timestamp(), row.order_id, row.item_id)


def _groups(
    rows: Sequence[OrderCandidateDTO], scope: BindingScope
) -> list[tuple[OrderCandidateDTO, ...]]:
    ordered = sorted(rows, key=_sort_key)
    if scope == "item":
        return [(row,) for row in ordered]
    groups: list[list[OrderCandidateDTO]] = []
    for row in ordered:
        if groups and groups[-1][0].order_id == row.order_id:
            groups[-1].append(row)
        else:
            groups.append([row])
    return [tuple(group) for group in groups]


def _decide(
    groups: Sequence[tuple[OrderCandidateDTO, ...]],
    request: ResolveRequest,
    source: BindingSource,
) -> ResolutionResult:
    if len(groups) >= 2:
        return _card(groups, request)
    if len(groups) == 1:
        # The page the buyer opened is an explicit choice of that order.
        return _bound(groups[0], source, confirmed=source == "entry_context")
    return UnresolvedResolution(message=VERIFY_ORDER)


def _bound(
    group: Sequence[OrderCandidateDTO], source: BindingSource, *, confirmed: bool
) -> BoundResolution:
    return BoundResolution(
        binding=_binding(group, source, confirmed=confirmed), summary=_summary(group)
    )


def _binding(
    group: Sequence[OrderCandidateDTO], source: BindingSource, *, confirmed: bool
) -> EntityBinding:
    first = group[0]
    single = first if len(group) == 1 else None
    return EntityBinding(
        order_id=first.order_id,
        item_id=None if single is None else single.item_id,
        sku_id=None if single is None else single.sku_id,
        product_id=None if single is None else single.product_id,
        shop_id=first.shop_id,
        order_version=first.version,
        confirmed_by_user=confirmed,
        binding_source=source,
    )


def _summary(group: Sequence[OrderCandidateDTO]) -> str:
    names = "、".join(row.product_name for row in group)
    specs = "、".join(f"{key}：{value}" for row in group for key, value in row.specs.items())
    return f"{group[0].order_id} {names} {specs}".strip()


def _card(
    groups: Sequence[tuple[OrderCandidateDTO, ...]], request: ResolveRequest
) -> AmbiguousResolution:
    options = tuple(_option(group) for group in groups)
    card = DisambiguationCard(
        frame_id=request.frame_id,
        domain=request.domain,
        reason="multiple_matches",
        prompt="请选择要办理的订单",
        options=options,
    )
    return AmbiguousResolution(card=card, output_strict_mode=_strict(options))


def _option(group: Sequence[OrderCandidateDTO]) -> DisambiguationOption:
    first = group[0]
    specs = "、".join(f"{key}：{value}" for row in group for key, value in row.specs.items())
    return DisambiguationOption(
        option_id=first.item_id if len(group) == 1 else f"order:{first.order_id}",
        order_id=first.order_id,
        item_id=first.item_id,
        sku_id=first.sku_id,
        product_name="、".join(row.product_name for row in group),
        specs_summary=specs or "无规格",
        order_status=first.status,
        paid_cents=first.paid_cents if len(group) == 1 else sum(row.paid_cents for row in group),
        created_at=first.created_at,
    )


def _strict(options: Sequence[DisambiguationOption]) -> bool:
    for option in options:
        for text in (option.product_name, option.specs_summary):
            if InputGuard.inspect_external_text(text) != "none":
                return True
    return False


def _chosen(
    card: DisambiguationCard, message: str, clues: EntityClues
) -> DisambiguationOption | None:
    if clues.selected_option_id:
        return next(
            (item for item in card.options if item.option_id == clues.selected_option_id), None
        )
    index = _choice_index(message, len(card.options))
    if index is not None:
        return card.options[index]
    by_id = [item for item in card.options if item.order_id in message or item.item_id in message]
    if len(by_id) == 1:
        return by_id[0]
    return _text_choice(card.options, message)


def _choice_index(message: str, count: int) -> int | None:
    match = _INDEX.match(message.strip())
    if match is None:
        return None
    number = int(match.group(1))
    if 1 <= number <= count:
        return number - 1
    return None


def _text_choice(
    options: Sequence[DisambiguationOption], message: str
) -> DisambiguationOption | None:
    normalized = normalize_text(message)
    hits = [option for option in options if _option_mentioned(option, normalized)]
    if len(hits) == 1:
        return hits[0]
    return None


def _option_mentioned(option: DisambiguationOption, message: str) -> bool:
    tokens = [normalize_text(option.product_name), normalize_text(option.specs_summary)]
    tokens.extend(normalize_text(part) for part in re.split(r"[、：]", option.specs_summary))
    return any(token and len(token) >= 2 and token in message for token in tokens)
