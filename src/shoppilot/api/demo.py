"""Seed-derived presentation metadata and session-scoped offline demo participants."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import cache
from threading import RLock

from pydantic import RootModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.fsm import ChatRequest
from shoppilot.contracts.multimodal import ImageAttachment, VisualEvidence
from shoppilot.contracts.simulation import SimulationScenario
from shoppilot.contracts.task_stack import EntryContext
from shoppilot.contracts.workbench import AsyncEventTargets, DemoPresetId, DemoPresetInfo
from shoppilot.db.models import ServiceTask, TaskNotification
from shoppilot.eval.scenarios import (
    OfflineScript,
    list_builtin_scenarios,
    list_scripted_scenarios,
    load_offline_script,
)
from shoppilot.llm import ChatModelProtocol
from shoppilot.llm.fake import RoutedFakeChatModel, ScriptRoute
from shoppilot.multimodal import VisionEvidenceParserProtocol
from shoppilot.multimodal.fake import FakeVisionEvidenceParser
from shoppilot.multimodal.parser import parse_failure, validate_image


@cache
def presets() -> dict[DemoPresetId, tuple[SimulationScenario, DemoPresetInfo]]:
    inventory = list_scripted_scenarios()
    result = {}
    for case in list_builtin_scenarios():
        if case.demo_preset is None:
            continue
        key = RootModel[DemoPresetId].model_validate(case.demo_preset).root
        if key in result:
            raise ValueError(f"Duplicate demo preset: {key}")
        seed, buyer = case.initial_db_seed, case.user_persona
        script = (
            load_offline_script(case.scenario_id, scenario=case)
            if case.scenario_id in inventory
            else None
        )
        orders = {o.order_id for o in seed.orders if o.user_id == buyer.buyer_user_id}
        entries = (
            EntryContext(entry_type="platform"),
            *(
                EntryContext(entry_type="shop", shop_id=shop)
                for shop in sorted({p.shop_id for p in seed.products})
            ),
            *(
                EntryContext(entry_type="product", product_id=p.product_id, shop_id=p.shop_id)
                for p in seed.products
            ),
            *(EntryContext(entry_type="order", order_id=o) for o in sorted(orders)),
        )
        result[key] = (
            case,
            DemoPresetInfo(
                preset_id=key,
                scenario_id=case.scenario_id,
                title=case.title,
                category=case.category,
                buyer_user_id=buyer.buyer_user_id,
                goal_summary=buyer.goal_summary,
                suggested_prompts=script.buyer_messages if script else (buyer.goal_summary,),
                initial_entry_context=buyer.initial_entry_context,
                available_entries=entries,
                async_event_targets=AsyncEventTargets(
                    after_sales=tuple(a for a in seed.after_sales if a.order_id in orders),
                    shipments=tuple(s for s in seed.shipments if s.order_id in orders),
                ),
                has_offline_script=script is not None,
            ),
        )
    return result


class DemoRouting:
    """Only a turn on a reset-initialized demo may consume its scripts."""

    def __init__(
        self,
        settings: Settings,
        fallback: ChatModelProtocol,
        vision: VisionEvidenceParserProtocol,
        sessions: Callable[[], Session],
    ) -> None:
        self.open_session = sessions
        self.settings = settings
        self.fallback = fallback
        self.vision = vision
        self.script: OfflineScript | None = None
        self.buyer: str | None = None
        self.sessions: dict[str, RoutedFakeChatModel] = {}
        self.current: ContextVar[RoutedFakeChatModel | None] = ContextVar(
            "demo_participant", default=None
        )
        self.lock = RLock()

    def reset(self, key: str, buyer: str, script: OfflineScript) -> None:
        self.script = script
        self.buyer = buyer
        self.sessions = {
            key: RoutedFakeChatModel({role: steps for role, steps in script.sut_steps.items()})
        }

    def _wakeup(self, body: ChatRequest, script: OfflineScript) -> RoutedFakeChatModel | None:
        # Resolve the same buyer-owned notification and task as the live wakeup path.
        # An older notification must still show the latest fulfillment and settlement.
        with self.open_session() as session:
            task = session.scalar(
                select(ServiceTask)
                .join(TaskNotification, TaskNotification.task_id == ServiceTask.task_id)
                .where(
                    TaskNotification.notification_id == body.wakeup_notification_id,
                    TaskNotification.audience == "buyer",
                    TaskNotification.user_id == body.user_id,
                    ServiceTask.user_id == body.user_id,
                )
            )
        if task is None:
            # Let the supervisor perform its normal authorization refusal and audit.
            return None
        progress = (
            f"该售后记录的履约阶段为 {task.fulfillment_state}，"
            f"结算阶段为 {task.settlement_state}"
        )
        steps = dict(script.wakeup_steps)
        planner = []
        for step in steps.get("planner", ()):
            fields = step.structured or {}
            question = fields.get("clarification_question")
            if isinstance(question, str):
                step = replace(
                    step,
                    structured={
                        **fields,
                        "clarification_question": question.replace("{task_progress}", progress),
                    },
                )
            planner.append(step)
        steps["planner"] = tuple(planner)
        return RoutedFakeChatModel({role: items for role, items in steps.items()})

    @contextmanager
    def turn(self, body: ChatRequest) -> Iterator[None]:
        if self.script is None:
            yield
            return
        with self.lock:
            participant = self.sessions.get(body.session_id)
            if body.user_id != self.buyer:
                participant = None
            elif (
                participant is None
                and body.wakeup_notification_id
                and self.script
                and self.script.wakeup_steps
            ):
                # Supervisor validates notification ownership before the planner can consume a step.
                participant = self._wakeup(body, self.script)
            token = self.current.set(participant)
            try:
                yield
                if participant is not None:
                    self.sessions[body.session_id] = participant
            finally:
                self.current.reset(token)

    def for_role(self, role: ScriptRoute) -> ChatModelProtocol:
        participant = self.current.get()
        return participant.for_role(role) if participant is not None else self.fallback

    def parse(self, attachment: ImageAttachment) -> VisualEvidence:
        if self.current.get() is None or self.script is None:
            return self.vision.parse(attachment)
        image = validate_image(attachment, self.settings.vision_max_image_bytes)
        saved = self.script.vision_observations.get(image.attachment_id)
        if saved is not None:
            fixture = VisualEvidence.from_observation(saved, image.attachment_id)
            return FakeVisionEvidenceParser(self.settings, {image.attachment_id: fixture}).parse(
                image
            )
        if image.kind_hint == "damaged_product":
            return VisualEvidence(
                attachment_id=image.attachment_id,
                kind=image.kind_hint,
                confidence=1,
                damage_part="外壳",
                damage_severity="minor",
                damage_summary="离线演示：外壳有划痕。",
                needs_human_review=False,
            )
        if image.kind_hint == "waybill":
            return VisualEvidence(
                attachment_id=image.attachment_id,
                kind=image.kind_hint,
                confidence=1,
                carrier="演示承运商",
                tracking_no="DEMO-WAYBILL",
                needs_human_review=False,
            )
        return parse_failure(image.attachment_id, None)
