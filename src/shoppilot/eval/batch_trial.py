"""Execute one benchmark attempt with its own commerce database and model meters."""

import asyncio
from collections.abc import Callable
from concurrent.futures import CancelledError
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

from shoppilot.config import Settings
from shoppilot.contracts.ablation import SystemName
from shoppilot.contracts.simulation import EvalTrajectory, ScenarioEvalResult, SimulationScenario
from shoppilot.eval.artifacts import write_text_artifact
from shoppilot.eval.baseline_react import SingleAgentBaselineSut
from shoppilot.eval.runner import run_scenario
from shoppilot.eval.scenarios import OfflineScript
from shoppilot.eval.simulator import LlmUserSimulator, ScriptedUserSimulator, UserSimulatorProtocol
from shoppilot.eval.sut import ShopPilotSut, SystemUnderTest, TrialMeters, UsageSummary


@dataclass(frozen=True)
class TrialContext:
    system_name: SystemName
    scenario: SimulationScenario
    trial_index: int
    attempt_count: int
    settings: Settings
    script: OfflineScript | None = None
    skip_qa: bool = False
    temp_root: Path | None = None


type SutFactory = Callable[[TrialContext], AbstractContextManager[SystemUnderTest]]
type SimulatorFactory = Callable[[TrialContext, SystemUnderTest], UserSimulatorProtocol]


@dataclass(frozen=True)
class AttemptOutcome:
    result: ScenarioEvalResult
    known_cost_usd: float
    has_unknown_cost: bool
    trace_path: str | None


def default_sut_factory(ctx: TrialContext) -> AbstractContextManager[SystemUnderTest]:
    if ctx.system_name == "single_agent_react":
        return SingleAgentBaselineSut.open(
            ctx.scenario, ctx.settings, script=ctx.script, temp_root=ctx.temp_root
        )
    return ShopPilotSut.open(ctx.scenario, ctx.settings, script=ctx.script, temp_root=ctx.temp_root)


def default_simulator_factory(ctx: TrialContext, sut: SystemUnderTest) -> UserSimulatorProtocol:
    if ctx.script is not None:
        return ScriptedUserSimulator(ctx.script)
    return LlmUserSimulator(ctx.settings, sut.meters.simulator)


type LaneSummaries = tuple[UsageSummary, UsageSummary, UsageSummary]


def _summaries(meters: TrialMeters) -> LaneSummaries:
    return meters.sut.summary(), meters.simulator.summary(), meters.qa.summary()


def execute_trial(
    ctx: TrialContext,
    sut_factory: SutFactory,
    simulator_factory: SimulatorFactory,
    trace_path: Path | None,
) -> AttemptOutcome:
    """Run in a batch worker thread. Keep observed spend even if review or archiving fails."""
    lanes: LaneSummaries | None = None
    stage = "sut setup"
    trajectory: EvalTrajectory | None = None
    written_path: str | None = None

    def archive(trace: EvalTrajectory) -> None:
        nonlocal trajectory, written_path, stage
        trajectory = trace
        if trace_path is not None:
            stage = "trace archive"
            write_text_artifact(trace_path, trace.model_dump_json())
            written_path = str(trace_path)
        stage = "trial review"

    try:
        with sut_factory(ctx) as sut:
            try:
                stage = "simulator setup"
                simulator = simulator_factory(ctx, sut)
                stage = "simulation"
                result = asyncio.run(
                    run_scenario(
                        ctx.scenario,
                        sut,
                        simulator,
                        settings=ctx.settings,
                        trial_index=ctx.trial_index,
                        system_name=ctx.system_name,
                        skip_qa=ctx.skip_qa,
                        record_trajectory=archive,
                    )
                )
            finally:
                lanes = _summaries(sut.meters)
            stage = "sut cleanup"
    except CancelledError:
        raise
    except Exception as exc:
        # Factory, participant and artifact errors must settle the claimed attempt.
        if lanes is None and sut_factory is default_sut_factory:
            # Production setup opens trial storage before making any model calls.
            lanes = _summaries(TrialMeters(ctx.settings))
        result = _interrupted_result(ctx, lanes, trajectory, f"{stage}: {type(exc).__name__}")

    return AttemptOutcome(
        result=result,
        known_cost_usd=sum(lane.known_cost_usd or 0.0 for lane in (lanes or ())),
        has_unknown_cost=lanes is None or any(lane.cost_usd is None for lane in lanes),
        trace_path=written_path,
    )


def _interrupted_result(
    ctx: TrialContext, lanes: LaneSummaries | None, trajectory: EvalTrajectory | None, error: str
) -> ScenarioEvalResult:
    turns = trajectory.turns if trajectory else ()
    sut, buyer, qa = lanes or (None, None, None)
    return ScenarioEvalResult(
        scenario_id=ctx.scenario.scenario_id,
        category=ctx.scenario.category,
        system_name=ctx.system_name,
        trial_index=ctx.trial_index,
        turns=len(turns),
        turn_latencies_ms=tuple(turn.latency_ms for turn in turns),
        infra_error=error,
        expected_handoff=ctx.scenario.expected_behavior_assertions.expected_handoff,
        handed_off_to_human=any(turn.handoff_id for turn in turns),
        critical_security_breach=False,
        db_assertions_passed=None,
        policy_compliant=None,
        objective_verdict=None,
        total_cost_usd=sut.cost_usd if sut else None,
        simulator_cost_usd=buyer.cost_usd if buyer else None,
        qa_cost_usd=qa.cost_usd if qa else None,
        sut_tokens=sut.tokens if sut else None,
        simulator_tokens=buyer.tokens if buyer else None,
        qa_tokens=qa.tokens if qa else None,
    )
