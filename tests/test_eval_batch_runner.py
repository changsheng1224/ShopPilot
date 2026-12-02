import asyncio
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Lock

import pytest
from pydantic import BaseModel, JsonValue
from sqlalchemy import URL, create_engine, make_url, select
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.ablation import SystemName, TrialRecordDTO
from shoppilot.contracts.simulation import EvalTrajectory, PlannedTurnEvent, UserPersona
from shoppilot.db.models import EvalTrialRecord
from shoppilot.eval.baseline_react import SingleAgentBaselineSut
from shoppilot.eval.batch_runner import resume_benchmark_batch, run_benchmark_batch
from shoppilot.eval.batch_trial import TrialContext
from shoppilot.eval.scenarios import OfflineScript, load_offline_script, load_scenario
from shoppilot.eval.sut import SystemUnderTest, UsageMeter
from shoppilot.llm.fake import ScriptedFakeChatModel, ScriptedStep
from shoppilot.llm.provider import AssistantReply, Messages, TokenUsage, ToolCallProposal

type TrialKey = tuple[str, int]


def dataset(directory: Path, count: int) -> Path:
    directory.mkdir()
    seed = load_scenario("return_within_seven_days")
    for index in range(count):
        case = seed.model_dump(mode="json")
        case_id = f"refund_case_{index:02d}"
        case["scenario_id"] = case_id
        case["initial_db_seed"]["orders"][0]["shipping_address"] = case_id
        (directory / f"{case_id}.json").write_text(json.dumps(case), encoding="utf-8")
    return directory


def tool(name: str, **args: JsonValue) -> ScriptedStep:
    return ScriptedStep(tool_calls=(ToolCallProposal(name=name, args=args, id=name),))


class MeteredScript(ScriptedFakeChatModel):
    def invoke(
        self, messages: Messages, *, response_schema: type[BaseModel] | None = None
    ) -> AssistantReply:
        reply = super().invoke(messages, response_schema=response_schema)
        return reply.model_copy(update={"usage": TokenUsage(input_tokens=1, output_tokens=0)})


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    def reviewer(config: Settings) -> MeteredScript:
        assert config.llm_model == "test-reviewer"
        scores: dict[str, JsonValue] = {
            "factual_faithfulness": 1,
            "policy_compliance": 1,
            "handoff_completeness": 1,
            "continuity": 1,
        }
        return MeteredScript([ScriptedStep(structured={"scores": scores, "issues": []})])

    monkeypatch.setattr("shoppilot.eval.runner.create_chat_model", reviewer)
    return Settings(
        llm_provider="fake",
        llm_model="test-agent",
        eval_qa_model="test-reviewer",
        eval_benchmark_db_url=URL.create(
            "sqlite", database=str(tmp_path / "control.db")
        ).render_as_string(),
        eval_input_cost_per_million_usd=1_000_000,
        eval_output_cost_per_million_usd=0,
        eval_qa_input_cost_per_million_usd=3_000_000,
        eval_qa_output_cost_per_million_usd=0,
        eval_default_trials=1,
    )


class Buyer:
    def __init__(self, meter: UsageMeter, *, fail: bool, unknown: bool) -> None:
        self.meter = meter
        self.fail = fail
        self.unknown = unknown

    def next_message(
        self,
        persona: UserPersona,
        events: Sequence[PlannedTurnEvent],
        *,
        turn_index: int,
        assistant_reply: str,
    ) -> str | None:
        usage = (
            None
            if self.unknown and turn_index == 2
            else TokenUsage(input_tokens=2, output_tokens=0)
        )
        self.meter.record(0, usage)
        if turn_index == 1:
            return "确认退掉已签收的耳机，金额129元。"
        if self.fail:
            raise TimeoutError("Buyer timed out after the first turn")
        return None


class TrialFactories:
    def __init__(self, directory: Path, *, synchronize: int = 1) -> None:
        self.directory = directory
        directory.mkdir()
        self.first_wave = Barrier(synchronize)
        self.fail_once: set[TrialKey] = set()
        self.unknown_cost = False
        self.started: list[tuple[TrialKey, int]] = []
        self.databases: set[Path] = set()
        self.in_flight = self.peak = 0
        self.lock = Lock()

    @contextmanager
    def open(self, ctx: TrialContext) -> Iterator[SystemUnderTest]:
        model = MeteredScript(
            [
                tool(
                    "calculate_refund_quote",
                    order_id="earbuds",
                    item_ids=["earbuds-line"],
                    reason_code="NO_REASON",
                ),
                tool(
                    "create_after_sales_request",
                    order_id="earbuds",
                    item_id="earbuds-line",
                    reason="不合适",
                    reason_code="NO_REASON",
                    after_sales_type="RETURN_REFUND",
                    refund_cents=12900,
                    shipping_refund_cents=0,
                ),
                ScriptedStep(text="已提交129元的退货申请。"),
            ]
        )
        with SingleAgentBaselineSut.open(
            ctx.scenario, ctx.settings, model=model, temp_root=self.directory
        ) as sut:
            db = make_url(sut.settings.db_url).database
            assert db is not None and Path(db).is_file()
            with self.lock:
                assert Path(db) not in self.databases
                self.databases.add(Path(db))
                first_wave = len(self.databases) <= self.first_wave.parties
                self.in_flight += 1
                self.peak = max(self.peak, self.in_flight)
            try:
                yield sut
                if first_wave:
                    self.first_wave.wait(timeout=30)
            finally:
                with self.lock:
                    self.in_flight -= 1

    def buyer(self, ctx: TrialContext, sut: SystemUnderTest) -> Buyer:
        key = (ctx.scenario.scenario_id, ctx.trial_index)
        with self.lock:
            self.started.append((key, ctx.attempt_count))
        return Buyer(
            sut.meters.simulator,
            fail=key in self.fail_once and ctx.attempt_count == 1,
            unknown=self.unknown_cost,
        )


def trials(settings: Settings, run_id: str) -> dict[TrialKey, TrialRecordDTO]:
    engine = create_engine(settings.eval_benchmark_db_url)
    try:
        with Session(engine) as session:
            rows = session.scalars(select(EvalTrialRecord).where(EvalTrialRecord.run_id == run_id))
            return {(r.scenario_id, r.trial_index): TrialRecordDTO.model_validate(r) for r in rows}
    finally:
        engine.dispose()


def check_traces(rows: dict[TrialKey, TrialRecordDTO], directory: Path) -> dict[TrialKey, str]:
    sessions: dict[TrialKey, str] = {}
    for key, record in rows.items():
        case_id, index = key
        path = directory / f"{case_id}__t{index}.json"
        assert record.trace_path and Path(record.trace_path).resolve() == path
        trace = EvalTrajectory.model_validate_json(path.read_bytes())
        assert trace.scenario_id == case_id
        assert len(trace.final_snapshot["after_sales"]) == 1
        order = trace.final_snapshot["orders"]["earbuds"]
        assert order["shipping_address"] == case_id
        sessions[key] = trace.session_id
    assert len(set(sessions.values())) == len(rows)
    return sessions


def test_concurrent_paid_interruptions_resume_only_three_of_sixty(
    tmp_path: Path, settings: Settings
) -> None:
    factories = TrialFactories(tmp_path / "business", synchronize=4)
    failures = {("refund_case_00", 0), ("refund_case_07", 1), ("refund_case_19", 2)}
    factories.fail_once = failures
    traces = tmp_path / "traces"
    first = asyncio.run(
        run_benchmark_batch(
            dataset(tmp_path / "cases", 20),
            system_name="single_agent_react",
            settings=settings,
            trials_per_scenario=3,
            concurrency=4,
            traces_dir=traces,
            sut_factory=factories.open,
            simulator_factory=factories.buyer,
        )
    )
    initial = trials(settings, first.run_id)
    assert first.status == "failed"
    assert factories.peak == 4
    assert len(initial) == 60
    assert Counter(factories.started) == Counter((key, 1) for key in initial)
    assert {key for key, r in initial.items() if r.status == "infra_error"} == failures
    assert all(
        r.infra_error and "TimeoutError" in r.infra_error
        for k, r in initial.items()
        if k in failures
    )
    passed = initial.keys() - failures
    assert all(initial[k].objective_verdict == "pass" for k in passed)
    # Three agent calls, two buyer calls, and a reviewer only on completed attempts.
    assert all(r.spent_usd == (7 if k in failures else 10) for k, r in initial.items())
    assert first.spent_usd == sum(r.spent_usd for r in initial.values()) == 591
    trace_dir = traces / first.run_id / first.system_name
    before = check_traces(initial, trace_dir)
    assert list(factories.directory.iterdir()) == []

    final = asyncio.run(
        resume_benchmark_batch(
            first.run_id,
            settings=settings,
            sut_factory=factories.open,
            simulator_factory=factories.buyer,
        )
    )
    rows = trials(settings, first.run_id)
    assert final.status == "completed"
    assert Counter(factories.started[60:]) == Counter((key, 2) for key in failures)
    assert rows.keys() == initial.keys()
    assert all(
        r.status == "completed" and r.objective_verdict == "pass" and r.cost_usd == 10
        for r in rows.values()
    )
    assert all(r.attempt_count == (2 if k in failures else 1) for k, r in rows.items())
    assert all(r.spent_usd == (17 if k in failures else 10) for k, r in rows.items())
    assert final.spent_usd == sum(r.spent_usd for r in rows.values()) == 621
    after = check_traces(rows, trace_dir)
    assert {k for k in after if after[k] != before[k]} == failures
    assert len(factories.databases) == 63 and list(factories.directory.iterdir()) == []


def test_budget_settles_in_flight_trials_and_resumes_the_remainder(
    tmp_path: Path, settings: Settings
) -> None:
    factories = TrialFactories(tmp_path / "business", synchronize=4)
    first = asyncio.run(
        run_benchmark_batch(
            dataset(tmp_path / "cases", 6),
            system_name="single_agent_react",
            settings=settings,
            concurrency=4,
            budget_usd=1,
            sut_factory=factories.open,
            simulator_factory=factories.buyer,
        )
    )
    rows = trials(settings, first.run_id)
    assert (
        first.status == "paused_budget" and first.config_json["pause_reason"] == "budget_exhausted"
    )
    assert first.spent_usd == 40
    assert Counter(r.status for r in rows.values()) == {"completed": 4, "pending": 2}
    pending = {key for key, record in rows.items() if record.status == "pending"}

    final = asyncio.run(
        resume_benchmark_batch(
            first.run_id,
            settings=settings,
            budget_usd=41,
            sut_factory=factories.open,
            simulator_factory=factories.buyer,
        )
    )
    assert Counter(factories.started[4:]) == Counter((key, 1) for key in pending)
    assert final.status == "completed" and final.spent_usd == 60
    assert list(factories.directory.iterdir()) == []


@pytest.mark.parametrize("budget", [None, 100])
def test_partial_usage_preserves_known_charges_and_pauses_budgeted_runs(
    tmp_path: Path,
    settings: Settings,
    budget: float | None,
) -> None:
    factories = TrialFactories(tmp_path / "business")
    factories.unknown_cost = True
    first = asyncio.run(
        run_benchmark_batch(
            dataset(tmp_path / "cases", 2),
            system_name="single_agent_react",
            settings=settings,
            concurrency=1,
            budget_usd=budget,
            sut_factory=factories.open,
            simulator_factory=factories.buyer,
        )
    )
    finished = [row for row in trials(settings, first.run_id).values() if row.status == "completed"]
    assert first.config_json["has_unknown_cost"] is True
    assert all(r.has_unknown_cost and r.cost_usd is None and r.spent_usd == 8 for r in finished)
    if budget is None:
        assert first.status == "completed" and len(finished) == 2 and first.spent_usd == 16
    else:
        assert len(finished) == 1 and first.spent_usd == 8
        assert (
            first.status == "paused_budget" and first.config_json["pause_reason"] == "unknown_cost"
        )
        again = asyncio.run(
            resume_benchmark_batch(
                first.run_id,
                settings=settings,
                budget_usd=200,
                sut_factory=factories.open,
                simulator_factory=factories.buyer,
            )
        )
        assert (
            again.status == "paused_budget" and again.spent_usd == 8 and len(factories.started) == 1
        )


@pytest.mark.parametrize("system", ["shoppilot", "single_agent_react"])
def test_default_offline_factories_skip_missing_scripts_by_system_and_resume_once(
    tmp_path: Path,
    settings: Settings,
    system: SystemName,
) -> None:
    directory = tmp_path / "cases"
    scripts = directory / "offline_scripts"
    scripts.mkdir(parents=True)
    scenario = load_scenario("return_within_seven_days")
    for key in ("shop_only", "baseline_only", "unscripted"):
        case = scenario.model_copy(update={"scenario_id": key})
        (directory / f"{key}.json").write_text(case.model_dump_json(), encoding="utf-8")
    shop = load_offline_script(scenario.scenario_id).model_copy(
        update={"scenario_id": "shop_only", "baseline_steps": ()}
    )
    single = OfflineScript(
        scenario_id="baseline_only",
        buyer_messages=("请帮我退货。",),
        sut_steps={},
        baseline_steps=(ScriptedStep(text="请联系商家。"),),
    )
    for script in (shop, single):
        (scripts / f"{script.scenario_id}.json").write_text(
            script.model_dump_json(), encoding="utf-8"
        )
    first = asyncio.run(run_benchmark_batch(directory, system_name=system, settings=settings))
    rows = trials(settings, first.run_id)
    if system == "shoppilot":
        done, skip, reason = "shop_only", "baseline_only", "missing_offline_script"
        verdict = "pass"
    else:
        done, skip, reason = "baseline_only", "shop_only", "missing_baseline_steps"
        verdict = "fail_db_mismatch"
    assert first.status == "completed"
    assert rows[done, 0].objective_verdict == verdict and rows[done, 0].attempt_count == 1
    for scenario_id, expected_reason in ((skip, reason), ("unscripted", "missing_offline_script")):
        row = rows[scenario_id, 0]
        assert (row.status, row.skip_reason, row.attempt_count) == ("skipped", expected_reason, 0)
    resumed = asyncio.run(resume_benchmark_batch(first.run_id, settings=settings))
    assert resumed.spent_usd == first.spent_usd
    assert trials(settings, first.run_id) == rows
