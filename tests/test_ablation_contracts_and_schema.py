"""Persisted benchmark inputs and reports cross the JSON and Alembic boundaries."""

import json

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from pydantic import ValidationError
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from alembic import command
from shoppilot.config import Settings
from shoppilot.contracts import ablation
from shoppilot.contracts.simulation import ScenarioProvenance, SimulationScenario
from shoppilot.db.migrations import migration_config
from shoppilot.db.models import Base, EvalBatchRun, EvalTrialRecord
from shoppilot.db.session import create_db_engine
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.eval.scenarios import load_scenario


def test_manifest_and_provenance_survive_dataset_serialization() -> None:
    seed = load_scenario("return_within_seven_days")
    assert seed.provenance is None
    provenance = ScenarioProvenance(
        source_template_id=seed.scenario_id, variant_tags=("price",), dataset_version="demo"
    )
    scenario = seed.model_copy(update={"provenance": provenance})
    assert (
        SimulationScenario.model_validate_json(scenario.model_dump_json()).provenance == provenance
    )
    manifest = dict(
        dataset_version="demo",
        generator_seed=17,
        total_scenarios=1,
        category_counts={seed.category: 1},
        content_hash="abc",
        template_ids={scenario.scenario_id: seed.scenario_id},
    )
    assert (
        ablation.BenchmarkDatasetManifest.model_validate_json(json.dumps(manifest)).total_scenarios
        == 1
    )
    with pytest.raises(ValidationError):
        ablation.BenchmarkDatasetManifest.model_validate({**manifest, "total_scenarios": 2})


def test_batch_migration_preserves_previous_schema(tmp_db_url: str) -> None:
    config = migration_config(tmp_db_url)
    command.upgrade(config, "0007_eval_qa_reports")
    engine = create_db_engine(tmp_db_url)
    try:
        original = set(inspect(engine).get_table_names())
        for _ in range(2):
            command.upgrade(config, "head")
            with engine.connect() as conn:
                context = MigrationContext.configure(conn)
                assert context.get_current_revision() == "0008_eval_benchmark_runs"
                assert compare_metadata(context, Base.metadata) == []
            assert set(inspect(engine).get_table_names()) - original == {
                "eval_batch_runs",
                "eval_trial_records",
            }
            command.downgrade(config, "-1")
            assert set(inspect(engine).get_table_names()) == original
    finally:
        engine.dispose()


def test_trial_identity_sampling_and_snapshot_isolation(db_session: Session) -> None:
    initial = export_db_snapshot(db_session)
    settings = Settings(
        llm_provider="openai_compatible",
        llm_model="agent",
        eval_simulator_model="buyer",
        llm_temperature=0.35,
    )
    sampling = ablation.BenchmarkSampling.from_settings(settings)
    row = EvalBatchRun(
        run_id="run",
        system_name="shoppilot",
        **sampling.model_dump(),
        dataset_version="d",
        dataset_path="scenarios",
        trials_per_scenario=3,
        concurrency=2,
        status="running",
        config_json={},
    )
    db_session.add(row)
    db_session.flush()
    identity = dict(
        run_id="run",
        system_name="shoppilot",
        scenario_id="s",
        trial_index=0,
        category="compound_goal",
        status="pending",
    )
    trial = EvalTrialRecord(trial_record_id="first", **identity)
    db_session.add(trial)
    db_session.commit()
    db_session.expire_all()
    archived = ablation.BatchRunRecordDTO.model_validate(row)
    assert (archived.temperature, archived.simulator_model) == (0.35, "buyer")
    assert ablation.TrialRecordDTO.model_validate(trial).result is None
    trial.status = "infra_error"
    trial.infra_error = "timeout"
    trial.attempt_count = 1
    trial.spent_usd = 0.3
    trial.has_unknown_cost = True
    db_session.flush()
    interrupted = ablation.TrialRecordDTO.model_validate(trial)
    assert interrupted.spent_usd == pytest.approx(0.3) and interrupted.has_unknown_cost
    with pytest.raises(ValidationError):
        ablation.TrialRecordDTO.model_validate(
            {**interrupted.model_dump(), "objective_verdict": "pass"}
        )
    with pytest.raises(IntegrityError), db_session.begin_nested():
        trial.objective_verdict = "pass"
        db_session.flush()
    trial.status = "completed"
    trial.infra_error = None
    trial.objective_verdict = "pass"
    trial.attempt_count = 2
    trial.result_json = {
        "scenario_id": "s",
        "trial_index": 0,
        "category": "compound_goal",
        "system_name": "shoppilot",
        "turns": 1,
        "db_assertions_passed": True,
        "policy_compliant": True,
        "objective_verdict": "pass",
        "critical_security_breach": False,
        "expected_handoff": False,
        "handed_off_to_human": False,
    }
    db_session.commit()
    db_session.refresh(trial)
    completed = ablation.TrialRecordDTO.model_validate(trial)
    assert completed.result and completed.result.objective_verdict == "pass"
    with pytest.raises(ValidationError, match="identity"):
        ablation.TrialRecordDTO.model_validate({**completed.model_dump(), "scenario_id": "other"})
    with pytest.raises(IntegrityError), db_session.begin_nested():
        db_session.add(EvalTrialRecord(trial_record_id="duplicate", **identity))
        db_session.flush()
    assert export_db_snapshot(db_session) == initial
    operational = export_db_snapshot(db_session, include_operational=True)
    assert set(operational["eval_trial_records"]) == {"first"}
    assert set(operational["eval_batch_runs"]) == {"run"}


def test_sampling_requires_reproducible_online_parameters() -> None:
    online = Settings(llm_provider="openai_compatible", llm_model="agent")
    with pytest.raises(ValueError, match="temperature"):
        ablation.BenchmarkSampling.from_settings(online)
    settings = online.model_copy(update={"llm_temperature": 0.0})
    assert ablation.BenchmarkSampling.from_settings(settings).simulator_model == "agent"
    offline = ablation.BenchmarkSampling.from_settings(Settings(llm_provider="fake"))
    assert offline.offline and offline.temperature is None and offline.simulator_model == "scripted"


def test_summary_preserves_missing_samples_and_rejects_invalid_rates() -> None:
    metrics = dict(
        total_scenarios=1,
        completed_trials=0,
        infra_error_trials=1,
        skipped_trials=0,
        pass_at_1=0.0,
        scenario_mean_pass_at_1=None,
        pass_at_k=None,
        pass_power_k=None,
        incomplete_scenarios=["s"],
        policy_violation_rate=0.0,
        db_mismatch_rate=0.0,
        verdict_counts={
            v: 0
            for v in (
                "pass",
                "fail_db_mismatch",
                "fail_policy_violation",
                "fail_unnecessary_handoff",
            )
        },
        critical_security_breaches=0,
        complex_after_sales_fcr=0.0,
        unnecessary_handoff_rate=0.0,
        missed_handoff_rate=0.0,
        p50_turn_latency_ms=0.0,
        p95_turn_latency_ms=0.0,
        avg_cost_per_session_usd=None,
        avg_tokens_per_session=None,
    )
    summary = dict(
        **metrics,
        system_name="shoppilot",
        model_id="scripted",
        temperature=None,
        simulator_model="scripted",
        offline=True,
        dataset_version="d",
        trials_per_scenario=3,
        category_breakdown={"compound_goal": metrics},
    )
    saved = ablation.SystemBenchmarkSummary.model_validate_json(json.dumps(summary))
    assert saved.pass_power_k is None and saved.category_breakdown[
        "compound_goal"
    ].incomplete_scenarios == ("s",)
    for changes in (
        {"system_name": "custom"},
        {"pass_at_k": 1.2},
        {"verdict_counts": {"pass": 1}},
        {"avg_cost_per_session_usd": -0.1},
        {"policy_violation_rate": -1},
    ):
        with pytest.raises(ValidationError):
            ablation.SystemBenchmarkSummary.model_validate({**summary, **changes})


def test_report_round_trip_keeps_signed_deltas_and_case_evidence() -> None:
    category = dict(
        total_scenarios=1,
        completed_trials=1,
        infra_error_trials=0,
        skipped_trials=0,
        pass_at_1=1.0,
        scenario_mean_pass_at_1=1.0,
        pass_at_k=1.0,
        pass_power_k=1.0,
        incomplete_scenarios=[],
        policy_violation_rate=0.0,
        db_mismatch_rate=0.0,
        verdict_counts={
            "pass": 1,
            "fail_db_mismatch": 0,
            "fail_policy_violation": 0,
            "fail_unnecessary_handoff": 0,
        },
        critical_security_breaches=0,
        complex_after_sales_fcr=1.0,
        unnecessary_handoff_rate=0.0,
        missed_handoff_rate=0.0,
        p50_turn_latency_ms=7.0,
        p95_turn_latency_ms=7.0,
        avg_cost_per_session_usd=None,
        avg_tokens_per_session=50.0,
    )

    def summary(system: str, metrics: dict[str, object]) -> dict[str, object]:
        return dict(
            metrics,
            system_name=system,
            dataset_version="d",
            trials_per_scenario=1,
            category_breakdown={"compound_goal": metrics},
            model_id="agent",
            offline=False,
            temperature=0.25,
            simulator_model="buyer",
        )

    incorrect = dict(
        category,
        pass_at_1=0.0,
        scenario_mean_pass_at_1=0.0,
        pass_at_k=0.0,
        pass_power_k=0.0,
        db_mismatch_rate=1.0,
        complex_after_sales_fcr=0.0,
        verdict_counts={
            "pass": 0,
            "fail_db_mismatch": 1,
            "fail_policy_violation": 0,
            "fail_unnecessary_handoff": 0,
        },
    )
    case = dict(
        scenario_id="s",
        category="compound_goal",
        baseline_verdict="fail_db_mismatch",
        shoppilot_verdict="pass",
        summary="Incorrect order changed",
        baseline_failures=["order mismatch"],
        shoppilot_failures=[],
        db_diff_summary="orders[o].status",
        baseline_trace_path="baseline/s.json",
    )
    delta = {"db_mismatch_rate": {"absolute": -100.0, "relative": -1.0}}
    payload = dict(
        baseline=summary("single_agent_react", incorrect),
        shoppilot=summary("shoppilot", category),
        metric_deltas=delta,
        category_deltas={"compound_goal": delta},
        top_wins=[case],
        shoppilot_bad_cases=[],
    )
    report = ablation.AblationComparisonReport.model_validate_json(json.dumps(payload))
    assert report.category_deltas["compound_goal"]["db_mismatch_rate"].absolute == -100
    assert report.top_wins[0].baseline_trace_path == "baseline/s.json"
    with pytest.raises(ValidationError, match="systems"):
        ablation.AblationComparisonReport.model_validate(
            {**payload, "baseline": payload["shoppilot"]}
        )
