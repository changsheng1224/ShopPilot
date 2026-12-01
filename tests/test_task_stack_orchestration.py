"""Supervisor interruption, resume and entity pre-checks on the multi-order seed."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from langchain_core.messages import convert_to_messages
from pydantic import BaseModel, JsonValue
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from shoppilot.agents import Supervisor
from shoppilot.agents.aggregator import ModelFor
from shoppilot.config import Settings
from shoppilot.contracts.confirmation import confirmation_business_args
from shoppilot.contracts.fsm import ChatRequest, ConfirmationSnapshot
from shoppilot.contracts.guardrail import OutputFactContext
from shoppilot.contracts.multi_agent import SubtaskSlot
from shoppilot.db.migrations import upgrade_head
from shoppilot.db.models import AfterSales, Order, OrderItem
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path, reset_and_load_seed
from shoppilot.db.session import SessionLocal, create_db_engine
from shoppilot.db.snapshot import Snapshot, export_db_snapshot
from shoppilot.graphs.checkpointer import open_checkpointer
from shoppilot.graphs.legacy_checkpoint import upgrade_slot_checkpoint
from shoppilot.guardrails.input_guard import InputGuard
from shoppilot.guardrails.output_guard import (
    OutputComplianceGuard,
    OutputGuardOutcome,
    Regenerate,
)
from shoppilot.llm.fake import RoutedFakeChatModel, ScriptedFakeChatModel, ScriptedStep, ScriptRoute
from shoppilot.llm.provider import AssistantReply, Messages, ToolCallProposal
from shoppilot.multimodal import FakeVisionEvidenceParser
from shoppilot.state.task_stack import TaskStack

type Routes = dict[ScriptRoute, list[ScriptedStep]]


def record(value: JsonValue) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise AssertionError(value)
    return value


def request(message: str) -> ChatRequest:
    return ChatRequest(session_id="conversation", user_id="buyer", message=message)


def step(action: str, *subtasks: dict[str, JsonValue]) -> ScriptedStep:
    return ScriptedStep(
        structured={"action": action, "abandoned_subtask_ids": [], "subtasks": list(subtasks)}
    )


def task(subtask_id: str, domain: str, goal: str, **clues: JsonValue) -> dict[str, JsonValue]:
    spec: dict[str, JsonValue] = {"subtask_id": subtask_id, "domain": domain, "goal": goal}
    if clues:
        spec["entity_clues"] = dict(clues)
    return spec


def tool(name: str, **args: JsonValue) -> ScriptedStep:
    return ScriptedStep(tool_calls=(ToolCallProposal(name=name, args=args, id=name),))


def refund_script(order_id: str, item_id: str) -> list[ScriptedStep]:
    return [
        ScriptedStep(
            structured={
                "intent": "RETURN_REFUND",
                "order_id": order_id,
                "reason": "左耳没声音",
                "reason_code": "QUALITY_DEFECT",
            }
        ),
        tool("get_order_detail", order_id=order_id),
        tool(
            "check_after_sales_eligibility",
            order_id=order_id,
            item_id=item_id,
            action_type="RETURN_REFUND",
            reason_code="QUALITY_DEFECT",
        ),
        tool(
            "calculate_refund_quote",
            order_id=order_id,
            item_ids=[item_id],
            reason_code="QUALITY_DEFECT",
        ),
    ]


class Site:
    def __init__(self, db_url: str, checkpoint: Path, now: datetime) -> None:
        self.db_url = db_url
        self.checkpoint = checkpoint
        self.now = now

    @contextmanager
    def open(
        self, models: ModelFor, *, clock: Callable[[], datetime] | None = None
    ) -> Iterator[tuple[Supervisor, Engine]]:
        engine = create_db_engine(self.db_url)
        try:
            with open_checkpointer(self.checkpoint) as saver:
                yield (
                    Supervisor(
                        lambda: SessionLocal(bind=engine),
                        saver,
                        models,
                        Settings(env="test"),
                        clock=clock or (lambda: self.now),
                        vision_parser=FakeVisionEvidenceParser(Settings(env="test")),
                    ),
                    engine,
                )
        finally:
            engine.dispose()


@pytest.fixture
def site(tmp_db_url: str, tmp_path: Path) -> Site:
    upgrade_head(tmp_db_url)
    engine = create_db_engine(tmp_db_url)
    try:
        with Session(engine) as session:
            seed = reset_and_load_seed(
                session, builtin_seed_path(BuiltinSeed.MULTI_ORDER), Settings(env="test")
            )
            return Site(tmp_db_url, tmp_path / "checkpoints.sqlite", seed.anchor_time)
    finally:
        engine.dispose()


def test_interrupt_isolates_the_return_and_resume_confirms_only_that_order(site: Site) -> None:
    opening: Routes = {
        "planner": [
            step(
                "dispatch",
                task(
                    "after_sales",
                    "after_sales",
                    "耳机退货",
                    explicit_order_id="earbuds-black",
                ),
            ),
            step(
                "interrupt_push",
                task("track", "order", "查物流", explicit_order_id="transit-bank"),
            ),
        ],
        "after_sales": refund_script("earbuds-black", "buds-line"),
        "order": [tool("get_shipment_tracking", order_id="transit-bank"), ScriptedStep()],
    }
    with site.open(RoutedFakeChatModel(opening).for_role) as (supervisor, engine):
        card = supervisor.turn(request("退掉黑色耳机，左耳没声音"))
        assert "请确认" in card["reply"] and card["frames"]["after_sales"]["status"] == "active"
        interrupted = supervisor.turn(request("先查一下订单 transit-bank 的物流"))
        assert interrupted["frames"]["after_sales"]["status"] == "suspended"
        assert "transit-bank" in interrupted["reply"] and "转运中心" in interrupted["reply"]
        reply = interrupted["reply"]
        assert reply.index("转运中心") < reply.index("是否继续办理此前挂起的【耳机退货】")
        assert "左耳没声音" not in interrupted["reply"]
        with Session(engine) as session:
            assert list(session.scalars(select(AfterSales))) == []
        snapshot = ConfirmationSnapshot.model_validate(
            SubtaskSlot.model_validate(card["subtask_slots"]["after_sales"]).domain_state[
                "confirmation_snapshot"
            ]
        )
    resume: Routes = {
        "planner": [step("resume_frame", task("after_sales", "after_sales", "耳机退货"))],
        "after_sales": [
            ScriptedStep(structured={"action": "confirm"}),
            tool("create_after_sales_request", **confirmation_business_args(snapshot)),
        ],
    }
    with site.open(RoutedFakeChatModel(resume).for_role) as (supervisor, engine):
        done = supervisor.turn(request("继续办理耳机退货，确认"))
        assert done["session_write_count"] == 1
        assert done["write_events"] == [[1, "earbuds-black"]]
        with Session(engine) as session:
            rows = list(session.scalars(select(AfterSales)))
            transit = session.get(Order, "transit-bank")
            assert [row.order_id for row in rows] == ["earbuds-black"]
            assert transit is not None and transit.version == 1


def test_shipped_order_cannot_resume_an_address_change(site: Site) -> None:
    scripts: Routes = {
        "planner": [
            step("dispatch", task("address", "order", "改地址", explicit_order_id="pending-kit")),
            step(
                "interrupt_push",
                task("track", "order", "查物流", explicit_order_id="transit-bank"),
            ),
            step("resume_frame", task("address", "order", "改地址")),
        ],
        "order": [
            tool("update_shipping_address", order_id="pending-kit", new_address="乙路9号"),
            tool("get_shipment_tracking", order_id="transit-bank"),
            ScriptedStep(),
        ],
    }
    with site.open(RoutedFakeChatModel(scripts).for_role) as (supervisor, engine):
        card = supervisor.turn(request("把待发货订单的地址改成乙路9号"))
        assert "乙路9号" in card["reply"] and card["session_write_count"] == 0
        supervisor.turn(request("先看充电宝物流"))
        with Session(engine) as session:
            order = session.get(Order, "pending-kit")
            assert order is not None
            order.status = "SHIPPED"
            order.shipped_at = site.now
            order.version += 1
            session.commit()
        shipped = _snapshot(engine)
        refused = supervisor.turn(request("确认"))
        assert "订单状态已变化" in refused["reply"] and refused["session_write_count"] == 0
        assert _snapshot(engine) == shipped
        with Session(engine) as session:
            order = session.get(Order, "pending-kit")
            assert order is not None and order.shipping_address == "演练地址甲"
            assert list(session.scalars(select(AfterSales))) == []


def test_expired_confirmation_and_cross_order_write_only_reshow(site: Site) -> None:
    clock = {"at": site.now}
    scripts: Routes = {
        "planner": [
            step("dispatch", task("address", "order", "改地址", explicit_order_id="pending-kit")),
            step("interrupt_push", task("track", "order", "查物流")),
            step("resume_frame", task("address", "order", "改地址")),
            step("continue", task("address", "order", "改地址")),
        ],
        "order": [
            tool("update_shipping_address", order_id="pending-kit", new_address="乙路9号"),
            tool("get_order_detail", order_id="transit-bank"),
            ScriptedStep(),
            ScriptedStep(structured={"action": "confirm"}),
        ],
    }
    with site.open(RoutedFakeChatModel(scripts).for_role, clock=lambda: clock["at"]) as (
        supervisor,
        engine,
    ):
        supervisor.turn(request("修改待发货地址"))
        supervisor.turn(request("先查一下订单 transit-bank 的物流"))
        clock["at"] = site.now + timedelta(seconds=1801)
        before = _snapshot(engine)
        reshown = supervisor.turn(request("确认"))
        assert "请重新确认" in reshown["reply"] and "乙路9号" in reshown["reply"]
        assert reshown["session_write_count"] == 0 and _snapshot(engine) == before
        done = supervisor.turn(request("确认修改地址"))
        assert done["session_write_count"] == 1 and "收货地址已更新" in done["reply"]
        with Session(engine) as session:
            order = session.get(Order, "pending-kit")
            assert order is not None and order.shipping_address == "乙路9号"


def test_cross_order_write_forces_the_suspended_card_to_be_confirmed_again(site: Site) -> None:
    engine = create_db_engine(site.db_url)
    try:
        _add_paid_order(engine)
    finally:
        engine.dispose()
    scripts: Routes = {
        "planner": [
            step("dispatch", task("address", "order", "改地址", explicit_order_id="pending-kit")),
            step("interrupt_push", task("cancel", "order", "取消订单", explicit_order_id="spare")),
            step("continue", task("cancel", "order", "取消订单")),
            step("resume_frame", task("address", "order", "改地址")),
            step("continue", task("address", "order", "改地址")),
        ],
        "order": [
            tool("update_shipping_address", order_id="pending-kit", new_address="乙路9号"),
            tool("cancel_order", order_id="spare", reason="不想要了"),
            ScriptedStep(structured={"action": "confirm"}),
            ScriptedStep(structured={"action": "confirm"}),
        ],
    }
    with site.open(RoutedFakeChatModel(scripts).for_role) as (supervisor, engine):
        supervisor.turn(request("先改待发货地址"))
        held = supervisor.turn(request("取消 spare 这个订单"))
        assert "spare" in held["reply"] and held["frames"]["address"]["status"] == "suspended"
        cancelled = supervisor.turn(request("确认取消 spare"))
        assert cancelled["session_write_count"] == 1
        assert cancelled["write_events"] == [[1, "spare"]]
        before = _snapshot(engine)
        reshown = supervisor.turn(request("确认"))
        assert "请重新确认" in reshown["reply"] and reshown["session_write_count"] == 1
        assert _snapshot(engine) == before
        done = supervisor.turn(request("确认修改地址"))
        assert done["session_write_count"] == 2
        with Session(engine) as session:
            address = session.get(Order, "pending-kit")
            spare = session.get(Order, "spare")
            assert address is not None and address.shipping_address == "乙路9号"
            assert spare is not None and spare.status == "CANCELLED"


def test_ambiguous_headphones_are_listed_and_a_choice_binds_that_order(site: Site) -> None:
    scripts: Routes = {
        "planner": [
            step("dispatch", task("return", "after_sales", "退耳机", product_keyword="耳机")),
            step("continue", task("return", "after_sales", "退耳机")),
        ],
        "after_sales": refund_script("earbuds-black", "buds-line"),
    }
    with site.open(RoutedFakeChatModel(scripts).for_role) as (supervisor, _engine):
        card = supervisor.turn(request("退掉耳机"))
        assert "earbuds-black" in card["reply"] and "headset-white" in card["reply"]
        assert card["subtask_outputs"]["return"]["status"] == "awaiting_user"
        chosen = supervisor.turn(request("2"))
        saved = record(chosen["subtask_slots"]["return"]["domain_state"])
        binding = record(saved["active_binding"])
        assert binding["order_id"] == "earbuds-black"
        assert binding["binding_source"] == "disambiguation"


def test_risky_catalog_text_stays_out_of_the_choice_card(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = InputGuard.inspect_external_text

    def inspect(text: str) -> str:
        if "耳机" in text:
            return "high"
        return original(text)

    monkeypatch.setattr(InputGuard, "inspect_external_text", inspect)
    scripts: Routes = {
        "planner": [
            step("dispatch", task("return", "after_sales", "退货", product_keyword="耳机"))
        ],
    }
    with site.open(RoutedFakeChatModel(scripts).for_role) as (supervisor, _engine):
        card = supervisor.turn(request("退掉耳机"))
    saved = record(card["subtask_outputs"]["return"]["structured_facts"])
    facts = saved["disambiguation"]
    rendered = card["reply"] + str(facts)
    assert "选项1" in rendered and "通勤" not in rendered and "头戴" not in rendered
    assert card["output_strict_mode"] is True


def test_null_plan_clarifies_and_missing_clues_still_reach_the_domain(site: Site) -> None:
    clarify_steps: Routes = {
        "planner": [ScriptedStep(structured={"action": None, "subtasks": []})]
    }
    clarify = RoutedFakeChatModel(clarify_steps)
    with site.open(clarify.for_role) as (supervisor, _engine):
        reply = supervisor.turn(request("你好"))
        assert "请说明" in reply["reply"] and not reply["subtask_slots"]
    continued_steps: Routes = {
        "planner": [step("dispatch", task("after_sales", "after_sales", "退货"))],
        "after_sales": refund_script("earbuds-black", "buds-line"),
    }
    continued = RoutedFakeChatModel(continued_steps)
    with site.open(continued.for_role) as (supervisor, _engine):
        supervisor.turn(request("我要退货"))
        assert continued.for_role("after_sales").recorded_calls


def test_after_sales_card_redisplays_after_a_write_on_another_order(site: Site) -> None:
    engine = create_db_engine(site.db_url)
    try:
        _add_paid_order(engine)
    finally:
        engine.dispose()
    opening: Routes = {
        "planner": [
            step(
                "dispatch",
                task("after_sales", "after_sales", "耳机退货", explicit_order_id="earbuds-black"),
            ),
            step("interrupt_push", task("cancel", "order", "取消订单", explicit_order_id="spare")),
            step("continue", task("cancel", "order", "取消订单")),
        ],
        "after_sales": refund_script("earbuds-black", "buds-line"),
        "order": [
            tool("cancel_order", order_id="spare", reason="不想要了"),
            ScriptedStep(structured={"action": "confirm"}),
        ],
    }
    with site.open(RoutedFakeChatModel(opening).for_role) as (supervisor, engine):
        card = supervisor.turn(request("退掉黑色耳机"))
        supervisor.turn(request("取消 spare"))
        cancelled = supervisor.turn(request("确认取消"))
        assert cancelled["session_write_count"] == 1
        snapshot = ConfirmationSnapshot.model_validate(
            SubtaskSlot.model_validate(card["subtask_slots"]["after_sales"]).domain_state[
                "confirmation_snapshot"
            ]
        )
    resume: Routes = {
        "planner": [
            step("resume_frame", task("after_sales", "after_sales", "耳机退货")),
            step("continue", task("after_sales", "after_sales", "耳机退货")),
        ],
        "after_sales": [
            ScriptedStep(structured={"action": "confirm"}),
            tool("create_after_sales_request", **confirmation_business_args(snapshot)),
        ],
    }
    with site.open(RoutedFakeChatModel(resume).for_role) as (supervisor, engine):
        before = _snapshot(engine)
        reshown = supervisor.turn(request("确认"))
        assert "请重新确认" in reshown["reply"] and reshown["session_write_count"] == 1
        assert _snapshot(engine) == before
        done = supervisor.turn(request("确认退货"))
        assert done["session_write_count"] == 2
        with Session(engine) as session:
            rows = list(session.scalars(select(AfterSales)))
            assert [row.order_id for row in rows] == ["earbuds-black"]


def test_blocked_redisplay_keeps_the_reconfirm_flag(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown = {"count": 0}
    original = OutputComplianceGuard.enforce

    def blocked(
        self: OutputComplianceGuard,
        candidate_reply: str,
        fact_context: OutputFactContext,
        *,
        fallback_reply: str,
        audit_session: Session,
        session_id: str,
        regenerate: Regenerate | None = None,
        template_only: bool = False,
    ) -> OutputGuardOutcome:
        if "请重新确认这项办理" in candidate_reply and shown["count"] == 0:
            shown["count"] += 1
            return OutputGuardOutcome(reply="这项服务暂时无法完成，请稍后再试。", decisions=())
        return original(
            self,
            candidate_reply,
            fact_context,
            fallback_reply=fallback_reply,
            audit_session=audit_session,
            session_id=session_id,
            regenerate=regenerate,
            template_only=template_only,
        )

    monkeypatch.setattr(OutputComplianceGuard, "enforce", blocked)
    scripts: Routes = {
        "planner": [
            step("dispatch", task("address", "order", "改地址", explicit_order_id="pending-kit")),
            step("interrupt_push", task("track", "order", "查物流")),
            step("resume_frame", task("address", "order", "改地址")),
            step("continue", task("address", "order", "改地址")),
            step("continue", task("address", "order", "改地址")),
        ],
        "order": [
            tool("update_shipping_address", order_id="pending-kit", new_address="乙路9号"),
            tool("get_order_detail", order_id="transit-bank"),
            ScriptedStep(),
            ScriptedStep(structured={"action": "confirm"}),
        ],
    }
    clock = {"at": site.now}
    with site.open(RoutedFakeChatModel(scripts).for_role, clock=lambda: clock["at"]) as (
        supervisor,
        _engine,
    ):
        supervisor.turn(request("修改地址"))
        supervisor.turn(request("先查物流"))
        clock["at"] = site.now + timedelta(seconds=1801)
        hidden = supervisor.turn(request("确认"))
        assert "请重新确认" not in hidden["reply"]
        assert hidden["frames"]["address"]["reconfirm_required"] is True
        assert hidden["session_write_count"] == 0
        again = supervisor.turn(request("确认"))
        assert "请重新确认" in again["reply"] and "乙路9号" in again["reply"]
        assert again["session_write_count"] == 0
        done = supervisor.turn(request("确认"))
        assert done["session_write_count"] == 1


def test_expedite_after_cancelling_another_order_keeps_the_suspended_version(site: Site) -> None:
    engine = create_db_engine(site.db_url)
    try:
        _add_paid_order(engine)
    finally:
        engine.dispose()
    scripts: Routes = {
        "planner": [
            step("dispatch", task("address", "order", "改地址", explicit_order_id="pending-kit")),
            step("interrupt_push", task("cancel", "order", "取消订单", explicit_order_id="spare")),
            step("continue", task("cancel", "order", "取消订单")),
            step(
                "interrupt_push",
                task("expedite", "order", "催发货", explicit_order_id="pending-kit"),
            ),
        ],
        "order": [
            tool("update_shipping_address", order_id="pending-kit", new_address="乙路9号"),
            tool("cancel_order", order_id="spare", reason="不想要了"),
            ScriptedStep(structured={"action": "confirm"}),
            tool(
                "register_expedite_shipment",
                order_id="pending-kit",
                user_id="buyer",
                summary="催发货",
                evidence_refs=[],
            ),
            ScriptedStep(structured={"buyer_requests_expedite": True, "order_id": "pending-kit"}),
        ],
    }
    with site.open(RoutedFakeChatModel(scripts).for_role) as (supervisor, engine):
        supervisor.turn(request("先改地址"))
        supervisor.turn(request("取消 spare"))
        supervisor.turn(request("确认取消"))
        expedited = supervisor.turn(request("给 pending-kit 催发货"))
        assert "已登记催发货" in expedited["reply"]
        assert expedited["frames"]["address"]["status"] == "suspended"
        with Session(engine) as session:
            order = session.get(Order, "pending-kit")
            assert order is not None and order.version == 1
            assert order.shipping_address == "演练地址甲"


class _RecordingPlanner(ScriptedFakeChatModel):
    def __init__(self, steps: list[ScriptedStep]) -> None:
        super().__init__(steps)
        self.payloads: list[str] = []

    def invoke(
        self, messages: Messages, *, response_schema: type[BaseModel] | None = None
    ) -> AssistantReply:
        text = "\n".join(str(message.text) for message in convert_to_messages(messages))
        self.payloads.append(text)
        return super().invoke(messages, response_schema=response_schema)


def test_planner_prompt_includes_suspended_frames_and_entry(site: Site) -> None:
    scripts: Routes = {
        "planner": [
            step(
                "dispatch",
                task("after_sales", "after_sales", "耳机退货", explicit_order_id="earbuds-black"),
            ),
            step(
                "interrupt_push",
                task("track", "order", "查物流", explicit_order_id="transit-bank"),
            ),
            ScriptedStep(
                structured={
                    "action": "clarify",
                    "clarification_question": "请说明您想继续办理哪一项业务。",
                    "subtasks": [],
                    "abandoned_subtask_ids": [],
                }
            ),
        ],
        "after_sales": refund_script("earbuds-black", "buds-line"),
        "order": [tool("get_shipment_tracking", order_id="transit-bank"), ScriptedStep()],
    }
    routed = RoutedFakeChatModel(scripts)
    planner = _RecordingPlanner(scripts["planner"])
    routed._models["planner"] = planner
    entry = {"entry_type": "order", "order_id": "earbuds-black"}
    with site.open(routed.for_role) as (supervisor, _engine):
        supervisor.turn(
            ChatRequest(
                session_id="conversation",
                user_id="buyer",
                message="退掉黑色耳机，左耳没声音",
                entry_context=entry,
            )
        )
        supervisor.turn(request("先查一下订单 transit-bank 的物流"))
        supervisor.turn(request("还要办什么"))
    payload = planner.payloads[-1]
    assert '"status": "suspended"' in payload
    assert '"frame_id": "after_sales"' in payload
    assert "resume_frame" in payload
    assert '"entry_context"' in payload and "earbuds-black" in payload
    assert "entity_clues" in payload
    assert "explicit_order_id" in payload


def test_missing_clues_still_disambiguate_two_headphones(site: Site) -> None:
    scripts: Routes = {
        "planner": [step("dispatch", task("pick", "after_sales", "退耳机"))],
    }
    with site.open(RoutedFakeChatModel(scripts).for_role) as (supervisor, engine):
        card = supervisor.turn(request("把耳机退了"))
        assert card["disambiguation"] is not None
        assert "129.00 元" in card["reply"] and "299.00 元" in card["reply"]
        assert "12900" not in card["reply"] and "29900" not in card["reply"]
        with Session(engine) as session:
            assert list(session.scalars(select(AfterSales))) == []


def test_address_shorthand_binds_the_whole_multi_item_order(site: Site) -> None:
    scripts: Routes = {
        "planner": [
            step("dispatch", task("address", "order", "改址", explicit_order_id="pending-kit"))
        ],
        "order": [tool("update_shipping_address", order_id="pending-kit", new_address="乙路9号")],
    }
    with site.open(RoutedFakeChatModel(scripts).for_role) as (supervisor, _engine):
        shown = supervisor.turn(request("帮我改址"))
        assert "请选择要办理的订单" not in shown["reply"]
        assert "pending-kit" in shown["reply"]
        assert record(record(shown["frames"]["address"])["binding"])["item_id"] is None


def test_bound_confirmation_refuses_to_switch_orders(site: Site) -> None:
    scripts: Routes = {
        "planner": [
            step("dispatch", task("address", "order", "改地址", explicit_order_id="pending-kit")),
            step("continue", task("address", "order", "改地址")),
        ],
        "order": [
            tool("update_shipping_address", order_id="pending-kit", new_address="乙路9号"),
            ScriptedStep(
                structured={
                    "action": "modify",
                    "changes": {"order_id": "earbuds-black", "new_address": "丙路1号"},
                }
            ),
        ],
    }
    with site.open(RoutedFakeChatModel(scripts).for_role) as (supervisor, engine):
        supervisor.turn(request("把 pending-kit 的地址改成乙路9号"))
        before = _snapshot(engine)
        revised = supervisor.turn(request("改成订单 earbuds-black"))
        slot = SubtaskSlot.model_validate(revised["subtask_slots"]["address"])
        assert "新发起" in revised["reply"]
        assert slot.order_id == "pending-kit"
        assert record(slot.domain_state["active_binding"])["order_id"] == "pending-kit"
        assert _snapshot(engine) == before


def test_init_pause_accepts_a_second_order_binding(site: Site) -> None:
    scripts: Routes = {
        "planner": [
            step("dispatch", task("after_sales", "after_sales", "售后")),
            step("continue", task("after_sales", "after_sales", "售后")),
        ],
        "after_sales": [
            ScriptedStep(structured={}),
            *refund_script("earbuds-black", "buds-line"),
        ],
    }
    with site.open(RoutedFakeChatModel(scripts).for_role) as (supervisor, _engine):
        asked = supervisor.turn(
            ChatRequest(
                session_id="conversation",
                user_id="buyer",
                message="这个订单怎么售后",
                entry_context={"entry_type": "order", "order_id": "earbuds-black"},
            )
        )
        assert "退货退款" in asked["reply"]
        followed = supervisor.turn(request("退货退款"))
        assert "请确认" in followed["reply"]


def test_v05_slots_upgrade_without_inventing_write_history(site: Site) -> None:
    waiting = SubtaskSlot(
        subtask_id="address",
        domain="order",
        status="awaiting_user",
        goal="改地址",
        order_id="pending-kit",
        order_version=1,
        domain_state={"order_card": {"order_id": "pending-kit"}},
    )
    finished = SubtaskSlot(
        subtask_id="sales", domain="sales", status="completed", goal="推荐", domain_state={}
    )
    stack = upgrade_slot_checkpoint(
        {
            "address": waiting.model_dump(mode="json"),
            "sales": finished.model_dump(mode="json"),
        },
        now=site.now,
        turn_index=2,
        write_epoch=4,
        max_open_frames=5,
    )
    assert stack.active_frame_id == "address"
    card = record(stack.frames["address"].domain_state["order_card"])
    assert card["order_id"] == "pending-kit"
    assert stack.frames["sales"].status == "completed"
    assert "sales" not in stack.frame_stack
    TaskStack.model_validate(stack.model_dump())


def _snapshot(engine: Engine) -> Snapshot:
    with Session(engine) as session:
        return export_db_snapshot(session, include_idempotency=True)


def _add_paid_order(engine: Engine) -> None:
    with Session(engine) as session:
        pending = session.get(Order, "pending-kit")
        assert pending is not None
        session.add(
            Order(
                order_id="spare",
                user_id="buyer",
                shop_id="power",
                paid_cents=15900,
                shipping_cents=0,
                shipping_address="演练地址甲",
                status="PAID",
                version=1,
                paid_at=pending.paid_at,
            )
        )
        session.add(
            OrderItem(
                item_id="spare-line",
                order_id="spare",
                sku_id="bank-blue",
                qty=1,
                unit_price_cents=15900,
                paid_cents=15900,
            )
        )
        session.commit()
