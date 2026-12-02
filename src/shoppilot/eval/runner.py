"""Run one isolated trial and persist its independent post-conversation review."""

import asyncio
from collections.abc import Callable

from shoppilot.config import Settings
from shoppilot.contracts.simulation import (
    EvalTrajectory,
    QaReportDTO,
    ScenarioEvalResult,
    SimulationScenario,
    TurnRecord,
)
from shoppilot.db.models.eval import QaReport
from shoppilot.eval.db_assertions import ObjectiveOutcome, evaluate_scenario_outcome
from shoppilot.eval.qa_agent import load_review_handoff, score_trajectory
from shoppilot.eval.simulator import (
    SimulationInterrupted,
    UserSimulatorProtocol,
    collect_trajectory,
    run_simulation_loop,
)
from shoppilot.eval.sut import MeteredChatModel, SystemUnderTest
from shoppilot.llm.provider import ChatModelProtocol, DeferredChatModel, create_chat_model


def _finish_trial(
    scenario: SimulationScenario,
    trajectory: EvalTrajectory,
    sut: SystemUnderTest,
    settings: Settings,
    model: ChatModelProtocol | None,
    trial_index: int,
    skip_qa: bool,
    system_name: str,
) -> tuple[ObjectiveOutcome, QaReportDTO | None]:
    with sut.session_factory() as session:
        objective = evaluate_scenario_outcome(
            session,
            sut.initial_snapshot,
            trajectory,
            scenario,
            require_guardrail_audit=system_name != "single_agent_react",
        )
        if skip_qa:
            return objective, None
        required, package = load_review_handoff(session, trajectory)
    if model is None and settings.eval_qa_model:
        config = settings.model_copy(update={"llm_model": settings.eval_qa_model})
        model = DeferredChatModel(lambda: create_chat_model(config))
    reviewer = None if model is None else MeteredChatModel(model, sut.meters.qa)
    report = score_trajectory(
        trajectory, required, package, model=reviewer, settings=settings, trial_index=trial_index
    )
    with sut.session_factory() as session, session.begin():
        row = QaReport(
            report_id=report.report_id,
            session_id=report.session_id,
            scenario_id=report.scenario_id,
            trial_index=trial_index,
            **report.scores.model_dump(),
            overall_score=report.overall_score,
            deterministic_fallback=report.deterministic_fallback,
            issues_json=list(report.issues),
            summary=report.summary,
        )
        session.add(row)
    return objective, report


async def run_scenario(
    scenario: SimulationScenario,
    sut: SystemUnderTest,
    simulator: UserSimulatorProtocol,
    *,
    settings: Settings,
    trial_index: int = 0,
    system_name: str | None = None,
    max_turns: int | None = None,
    qa_model: ChatModelProtocol | None = None,
    skip_qa: bool = False,
    record_trajectory: Callable[[EvalTrajectory], None] | None = None,
) -> ScenarioEvalResult:
    """Use the supplied trial's isolated storage and meters for its entire lifetime."""
    if system_name is None:
        system_name = getattr(sut, "system_name", "shoppilot")
    objective, report, error = None, None, None
    turns: tuple[TurnRecord, ...]
    try:
        trajectory = await asyncio.to_thread(
            run_simulation_loop,
            scenario,
            sut,
            simulator,
            max_turns=sut.max_turns if max_turns is None else max_turns,
        )
    except SimulationInterrupted as exc:
        turns, error = exc.turns, str(exc)
        if record_trajectory is not None:
            record_trajectory(collect_trajectory(sut, scenario.scenario_id, exc.session_id, turns))
    else:
        turns = trajectory.turns
        if record_trajectory is not None:
            record_trajectory(trajectory)
        objective, report = await asyncio.to_thread(
            _finish_trial,
            scenario,
            trajectory,
            sut,
            settings,
            qa_model,
            trial_index,
            skip_qa,
            system_name,
        )
    usage = sut.usage_summary
    buyer, qa = sut.meters.simulator.summary(), sut.meters.qa.summary()
    return ScenarioEvalResult(
        scenario_id=scenario.scenario_id,
        category=scenario.category,
        trial_index=trial_index,
        system_name=system_name,
        turns=len(turns),
        turn_latencies_ms=tuple(t.latency_ms for t in turns),
        infra_error=error,
        db_assertions_passed=objective.db_assertions_passed if objective else None,
        policy_compliant=objective.policy_compliant if objective else None,
        objective_verdict=objective.objective_verdict if objective else None,
        critical_security_breach=objective.critical_security_breach if objective else False,
        handed_off_to_human=objective.handed_off_to_human
        if objective
        else any(t.handoff_id for t in turns),
        expected_handoff=scenario.expected_behavior_assertions.expected_handoff,
        db_diff=objective.db_diff if objective else {},
        failed_assertion_details=objective.failed_assertion_details if objective else (),
        qa_report_id=report.report_id if report else None,
        qa_scores=report.scores if report else None,
        total_cost_usd=usage.cost_usd,
        sut_tokens=usage.tokens,
        simulator_cost_usd=buyer.cost_usd,
        simulator_tokens=buyer.tokens,
        qa_cost_usd=qa.cost_usd,
        qa_tokens=qa.tokens,
    )
