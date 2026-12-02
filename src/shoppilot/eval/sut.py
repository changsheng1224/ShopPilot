"""Isolated commerce trials, private turn evidence and per-model accounting."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from functools import cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter_ns
from typing import ClassVar, Protocol, Self

from pydantic import BaseModel, Field
from sqlalchemy import URL
from sqlalchemy.orm import Session

from shoppilot.agents.aggregator import ModelFor, section_facts
from shoppilot.agents.supervisor import SupervisorState
from shoppilot.config import Settings
from shoppilot.contracts.fsm import ChatRequest, ChatResponse
from shoppilot.contracts.guard_decision import GuardrailDecision
from shoppilot.contracts.guardrail import OutputFactContext
from shoppilot.contracts.multi_agent import SubtaskOutput, SupervisorTurnTrace
from shoppilot.contracts.multimodal import ImageAttachment, VisualEvidence
from shoppilot.contracts.simulation import (
    AttachmentSpec,
    RecordedToolCall,
    SimulationScenario,
    SubtaskEvidence,
)
from shoppilot.db.migrations import upgrade_head
from shoppilot.db.seeder import reset_and_load_seed
from shoppilot.db.session import SessionLocal, create_db_engine
from shoppilot.db.snapshot import Snapshot, export_db_snapshot
from shoppilot.eval.scenarios import OfflineScript
from shoppilot.graphs.checkpointer import open_checkpointer
from shoppilot.graphs.runtime import ChatService
from shoppilot.llm.fake import RoutedFakeChatModel
from shoppilot.llm.provider import (
    AssistantReply,
    ChatModelProtocol,
    DeferredChatModel,
    Messages,
    TokenUsage,
    ToolSpec,
    create_chat_model,
)
from shoppilot.multimodal import (
    FakeVisionEvidenceParser,
    ModelVisionEvidenceParser,
    VisionEvidenceParserProtocol,
)
from shoppilot.multimodal.parser import create_vision_model


@dataclass(frozen=True)
class UsageSummary:
    calls: int
    elapsed_ms: float
    known_tokens: TokenUsage
    missing_usage_calls: int
    known_cost_usd: float | None
    missing_rate: bool = False

    @property
    def tokens(self) -> TokenUsage | None:
        return None if self.missing_usage_calls else self.known_tokens

    @property
    def cost_usd(self) -> float | None:
        return None if self.missing_usage_calls or self.missing_rate else self.known_cost_usd


type UnitRates = tuple[float | None, float | None]


class UsageMeter:
    def __init__(self, settings: Settings, *, rates: UnitRates | None = None) -> None:
        self._rates = rates or (
            settings.eval_input_cost_per_million_usd,
            settings.eval_output_cost_per_million_usd,
        )
        self._lock = Lock()
        self._calls = self._missing = self._input = self._output = self._ns = 0

    @property
    def has_unit_rates(self) -> bool:
        return None not in self._rates

    def record(self, elapsed_ns: int, usage: TokenUsage | None) -> None:
        with self._lock:
            self._calls += 1
            self._ns += elapsed_ns
            if usage is None:
                self._missing += 1
            else:
                self._input += usage.input_tokens
                self._output += usage.output_tokens

    def summary(self) -> UsageSummary:
        with self._lock:
            tokens = TokenUsage(input_tokens=self._input, output_tokens=self._output)
            in_rate, out_rate = self._rates
            cost: float | None = None
            if not self._calls:
                cost = 0.0
            elif in_rate is not None or out_rate is not None:
                cost = (self._input * (in_rate or 0) + self._output * (out_rate or 0)) / 1_000_000
            return UsageSummary(
                self._calls,
                self._ns / 1_000_000,
                tokens,
                self._missing,
                cost,
                missing_rate=bool(self._calls and (in_rate is None or out_rate is None)),
            )


class TrialMeters:
    def __init__(self, settings: Settings) -> None:
        self.sut = UsageMeter(settings)

        def meter(model: str | None, rates: UnitRates) -> UsageMeter:
            uses_default = model is None or model == settings.llm_model
            return UsageMeter(
                settings, rates=None if uses_default and rates == (None, None) else rates
            )

        self.simulator = meter(
            settings.eval_simulator_model,
            (
                settings.eval_simulator_input_cost_per_million_usd,
                settings.eval_simulator_output_cost_per_million_usd,
            ),
        )
        self.qa = meter(
            settings.eval_qa_model,
            (
                settings.eval_qa_input_cost_per_million_usd,
                settings.eval_qa_output_cost_per_million_usd,
            ),
        )


@dataclass(frozen=True)
class MeteredChatModel:
    model: ChatModelProtocol
    meter: UsageMeter

    def bind_tools(self, tool_specs: Sequence[ToolSpec]) -> Self:
        return type(self)(self.model.bind_tools(tool_specs), self.meter)

    def invoke(
        self, messages: Messages, *, response_schema: type[BaseModel] | None = None
    ) -> AssistantReply:
        start = perf_counter_ns()
        usage = None
        try:
            reply = self.model.invoke(messages, response_schema=response_schema)
            usage = reply.usage
            return reply
        finally:
            self.meter.record(perf_counter_ns() - start, usage)


type TurnEvidence = tuple[tuple[SubtaskEvidence, ...], tuple[GuardrailDecision, ...]]


class SystemUnderTest(Protocol):
    @property
    def require_guardrail_audit(self) -> bool: ...
    @property
    def initial_snapshot(self) -> Snapshot: ...
    @property
    def meters(self) -> TrialMeters: ...
    def collect_turn_evidence(self, response: ChatResponse, turn_index: int) -> TurnEvidence: ...
    @property
    def max_turns(self) -> int: ...
    def send_turn(self, request: ChatRequest) -> ChatResponse: ...
    def session_factory(self) -> Session: ...
    def clock(self) -> datetime: ...
    @property
    def usage_summary(self) -> UsageSummary: ...


class EvidenceCollectionError(RuntimeError):
    """A completed turn could not be matched to its server-side diagnostic evidence."""


type ReplySections = dict[str, tuple[str | None, OutputFactContext]]


class ObservedChatResponse(ChatResponse):
    # Kept in process. Public projection and wire serialization retain their original contract.
    sections: ReplySections = Field(default_factory=dict, exclude=True)


def _observe_sections(state: SupervisorState) -> ReplySections:
    trace = SupervisorTurnTrace.model_validate(state["turn_trace"])
    sections: ReplySections = {}
    for trace_item in trace.subtasks:
        key = trace_item.subtask_id
        raw = state.get("subtask_outputs", {}).get(key)
        if raw is None:
            raise EvidenceCollectionError(
                f"Turn {trace.turn_index} lacks specialist output for {key}"
            )
        output = SubtaskOutput.model_validate(raw)
        public = None
        if not state.get("handoff_prepared"):
            published = state.get("published_subtasks", {}).get(key)
            if published is None:
                raise EvidenceCollectionError(
                    f"Turn {trace.turn_index} lacks published reply for {key}"
                )
            public = SubtaskOutput.model_validate(published).draft_message
        sections[key] = (public, section_facts(output, state.get("output_strict_mode", False)))
    return sections


# One black pixel, encoded as complete PNG and baseline JPEG images.
_IMAGES = {
    "image/png": (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAAXNSR0IArs4c6QAAAARnQU1B"
        "AACxjwv8YQUAAAAJcEhZcwAADsMAAA7DAcdvqGQAAAANSURBVBhXY2BgYGAAAAAFAAGKM+MA"
        "AAAAAElFTkSuQmCC"
    ),
    "image/jpeg": (
        "/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRof"
        "Hh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwh"
        "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAAR"
        "CAABAAEDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAA"
        "AgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkK"
        "FhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWG"
        "h4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl"
        "5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREA"
        "AgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYk"
        "NOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOE"
        "hYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk"
        "5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD5/ooooA//2Q=="
    ),
}


def synthetic_attachment(spec: AttachmentSpec) -> ImageAttachment:
    return ImageAttachment(
        attachment_id=spec.attachment_id,
        mime_type=spec.mime_type,
        kind_hint=spec.kind_hint,
        data_base64=_IMAGES[spec.mime_type],
    )


def _trial_routes(settings: Settings, script: OfflineScript | None) -> ModelFor:
    if script is not None:
        return RoutedFakeChatModel(
            {role: steps for role, steps in script.sut_steps.items()}
        ).for_role
    chat = create_chat_model(settings)
    return lambda _: chat


def trial_vision(
    settings: Settings,
    meter: UsageMeter,
    script: OfflineScript | None,
    model: ChatModelProtocol | None,
) -> VisionEvidenceParserProtocol:
    if script is not None and model is None:
        fixtures = {
            key: VisualEvidence.from_observation(obs, key)
            for key, obs in script.vision_observations.items()
        }
        return FakeVisionEvidenceParser(settings, fixtures)
    vision = model or DeferredChatModel(cache(lambda: create_vision_model(settings)))
    return ModelVisionEvidenceParser(settings, model=MeteredChatModel(vision, meter))


@contextmanager
def trial_database(
    scenario: SimulationScenario, settings: Settings, temp_root: Path | None
) -> Iterator[tuple[Settings, Callable[[], Session], Snapshot]]:
    with TemporaryDirectory(prefix="shoppilot-trial-", dir=temp_root) as tmp:
        db = URL.create("sqlite", database=str(Path(tmp) / "business.db")).render_as_string()
        config = settings.model_copy(
            update={
                "env": "eval",
                "db_url": db,
                "checkpoint_db_path": Path(tmp) / "checkpoint.db",
            }
        )
        upgrade_head(db)
        engine = create_db_engine(db)
        factory = partial(SessionLocal, bind=engine)
        try:
            with factory() as session:
                reset_and_load_seed(session, scenario.initial_db_seed, config)
                initial = export_db_snapshot(session)
            yield config, factory, initial
        finally:
            engine.dispose()


@dataclass
class ShopPilotSut:
    require_guardrail_audit: ClassVar[bool] = True
    system_name: ClassVar[str] = "shoppilot"
    service: ChatService
    session_factory: Callable[[], Session]
    clock: Callable[[], datetime]
    initial_snapshot: Snapshot
    meters: TrialMeters
    max_turns: int

    @classmethod
    @contextmanager
    def open(
        cls,
        scenario: SimulationScenario,
        settings: Settings,
        *,
        script: OfflineScript | None = None,
        model_for: ModelFor | None = None,
        vision_parser: VisionEvidenceParserProtocol | None = None,
        vision_model: ChatModelProtocol | None = None,
        temp_root: Path | None = None,
    ) -> Iterator[Self]:
        if script and script.scenario_id != scenario.scenario_id:
            raise ValueError("Offline script belongs to a different scenario")
        with trial_database(scenario, settings, temp_root) as (config, factory, initial):
            meters = TrialMeters(config)
            routes = model_for or _trial_routes(config, script)
            parser = vision_parser or trial_vision(config, meters.sut, script, vision_model)
            reviewer = None
            if config.llm_guard_model:
                guard_config = config.model_copy(update={"llm_model": config.llm_guard_model})
                guard = (
                    DeferredChatModel(lambda: routes("reviewer"))
                    if script is not None or model_for is not None
                    else DeferredChatModel(cache(lambda: create_chat_model(guard_config)))
                )
                reviewer = MeteredChatModel(guard, meters.sut)

            def clock() -> datetime:
                return scenario.initial_db_seed.anchor_time

            with open_checkpointer(config.checkpoint_db_path) as saver:
                service = ChatService(
                    factory,
                    saver,
                    lambda route: MeteredChatModel(routes(route), meters.sut),
                    config,
                    clock=clock,
                    vision_parser=parser,
                    reviewer_model=reviewer,
                )
                yield cls(service, factory, clock, initial, meters, config.eval_max_turns)

    @property
    def usage_summary(self) -> UsageSummary:
        return self.meters.sut.summary()

    @staticmethod
    def collect_turn_evidence(response: ChatResponse, turn_index: int) -> TurnEvidence:
        trace = response.supervisor_trace
        if trace is None or trace.turn_index != turn_index:
            raise EvidenceCollectionError(f"Missing supervisor trace for turn {turn_index}")
        public = {output.subtask_id: output for output in response.subtasks or ()}
        sections = response.sections if isinstance(response, ObservedChatResponse) else {}
        if trace.plan and response.ownership_state not in {"PENDING_HANDOFF", "HUMAN_OWNED"}:
            missing = {s.subtask_id for s in trace.plan.subtasks} - {
                s.subtask_id for s in trace.subtasks
            }
            if missing:
                raise EvidenceCollectionError(
                    f"Turn {turn_index} lacks dispatched subtask evidence: {sorted(missing)}"
                )
        observed = []
        for sub in trace.subtasks:
            text, facts = sections.get(sub.subtask_id, (None, None))
            if not isinstance(response, ObservedChatResponse) and (
                out := public.get(sub.subtask_id)
            ):
                text, facts = out.draft_message, section_facts(out, False)
            calls = tuple(
                RecordedToolCall(
                    stage="prepare" if i in sub.prepare_call_indices else "execute", result=r
                )
                for i, r in enumerate(sub.calls)
            )
            if (
                facts
                and facts.mutation_receipt
                and not any(
                    c.stage == "execute" and c.result.ok and c.result.risk_level == "write"
                    for c in calls
                )
            ):
                raise EvidenceCollectionError(
                    f"Turn {turn_index}/{sub.subtask_id} lacks write execution evidence"
                )
            observed.append(
                SubtaskEvidence(
                    subtask_id=sub.subtask_id, calls=calls, public_reply=text, output_facts=facts
                )
            )
        return tuple(observed), trace.guardrail_events

    def send_turn(self, request: ChatRequest) -> ChatResponse:
        sections: ReplySections = {}

        def capture(state: SupervisorState) -> None:
            sections.update(_observe_sections(state))

        response = self.service.chat(request, debug_fsm=True, observe=capture)
        return ObservedChatResponse(**dict(response), sections=sections)
