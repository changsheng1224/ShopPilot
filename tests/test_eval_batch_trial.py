from concurrent.futures import CancelledError
from pathlib import Path
from typing import Never

import pytest

from shoppilot.config import Settings
from shoppilot.eval.batch_trial import (
    TrialContext,
    default_simulator_factory,
    default_sut_factory,
    execute_trial,
)
from shoppilot.eval.scenarios import load_offline_script, load_scenario
from shoppilot.eval.simulator import UserSimulatorProtocol
from shoppilot.eval.sut import SystemUnderTest
from shoppilot.llm.provider import TokenUsage


@pytest.fixture
def trial() -> TrialContext:
    scenario = load_scenario("return_within_seven_days")
    return TrialContext(
        "shoppilot",
        scenario,
        0,
        1,
        Settings(
            llm_provider="fake",
            eval_input_cost_per_million_usd=1,
            eval_output_cost_per_million_usd=2,
        ),
        script=load_offline_script(scenario.scenario_id, scenario=scenario),
    )


def test_failed_trace_archive_keeps_turns_and_observed_expense(
    trial: TrialContext, tmp_path: Path
) -> None:
    def buyer(ctx: TrialContext, sut: SystemUnderTest) -> UserSimulatorProtocol:
        sut.meters.simulator.record(1, TokenUsage(input_tokens=25, output_tokens=10))
        return default_simulator_factory(ctx, sut)

    blocked = tmp_path / "file"
    blocked.touch()
    outcome = execute_trial(trial, default_sut_factory, buyer, blocked / "trace.json")
    result = outcome.result
    assert result.infra_error and "archive" in result.infra_error
    assert result.turns > 0 and result.objective_verdict is None and outcome.trace_path is None
    assert outcome.known_cost_usd == result.simulator_cost_usd == pytest.approx(45 / 1_000_000)
    assert outcome.has_unknown_cost


def test_injected_setup_failure_without_meters_reports_unknown_cost(trial: TrialContext) -> None:
    def unavailable(ctx: TrialContext) -> Never:
        raise RuntimeError("Sandbox could not start")

    outcome = execute_trial(trial, unavailable, default_simulator_factory, None)
    result = outcome.result
    assert result.infra_error and "RuntimeError" in result.infra_error
    assert result.objective_verdict is None and result.total_cost_usd is None
    assert outcome.has_unknown_cost and outcome.known_cost_usd == 0


def test_cancelled_attempt_propagates(trial: TrialContext) -> None:
    def cancelled(ctx: TrialContext) -> Never:
        raise CancelledError()

    with pytest.raises(CancelledError):
        execute_trial(trial, cancelled, default_simulator_factory, None)
