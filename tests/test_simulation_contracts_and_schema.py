import json

import pytest
from pydantic import ValidationError
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from alembic import command
from shoppilot.config import Settings
from shoppilot.contracts.simulation import (
    EvalTrajectory,
    QaRubricScores,
    ScenarioEvalResult,
    SimulationScenario,
)
from shoppilot.db.migrations import migration_config
from shoppilot.db.models import QaReport
from shoppilot.db.seeder import demo_seed_path, reset_and_load_seed
from shoppilot.db.session import create_db_engine
from shoppilot.db.snapshot import export_db_snapshot


def scenario_payload() -> dict[str, object]:
    return {
        "scenario_id": "returns",
        "title": "Return the item",
        "category": "standard_after_sales",
        "initial_db_seed": {"anchor_time": "2026-01-01T00:00:00Z"},
        "user_persona": {"buyer_user_id": "buyer", "goal_summary": "Return the item"},
        "expected_db_assertions": {},
        "expected_behavior_assertions": {"expected_handoff": False},
    }


def test_scenario_round_trip_and_declared_goals() -> None:
    data = scenario_payload()
    data["user_persona"] = {
        "buyer_user_id": "buyer",
        "goal_summary": "Ask for assistance",
        "post_handoff_probe": "Hi?",
        "planned_events": [
            {
                "trigger_turn": 2,
                "instruction": "Show damage",
                "attachment_spec": {
                    "attachment_id": "damage",
                    "kind_hint": "damaged_product",
                    "mime_type": "image/png",
                },
            }
        ],
    }
    scenario = SimulationScenario.model_validate_json(json.dumps(data))
    assert scenario.initial_db_seed.anchor_time.utcoffset() is not None
    assert SimulationScenario.model_validate_json(scenario.model_dump_json()) == scenario
    data["category"] = "unknown"
    with pytest.raises(ValidationError, match="category"):
        SimulationScenario.model_validate(data)


@pytest.mark.parametrize(
    ("kind", "changes"),
    [
        ("RETURN_REFUND", {"refund_cents": 25.5}),
        ("REFUND_ONLY", {"reason_code": None}),
        ("EXCHANGE", {}),
        ("EXCHANGE", {"target_sku_id": "blue", "refund_cents": 1}),
        ("REFUND_ONLY", {"target_sku_id": "blue"}),
    ],
)
def test_scenario_rejects_unquotable_claims(kind: str, changes: dict[str, object]) -> None:
    claim = {
        "order_id": "o",
        "item_id": "i",
        "reason_code": "DAMAGED",
        "after_sales_type": kind,
        "status": "APPLIED",
        "refund_cents": 0,
        **changes,
    }
    with pytest.raises(ValidationError, match="after_sales"):
        SimulationScenario.model_validate(
            {**scenario_payload(), "expected_db_assertions": {"after_sales": [claim]}}
        )


def test_turn_evidence_retains_call_stage_and_checks_receipt_ownership() -> None:
    result = {"ok": True, "tool_name": "cancel_order", "risk_level": "write"}
    receipt = {
        "ok": True, "idempotency_key": "key", "replayed": False,
        "entity_type": "order", "entity_id": "A",
    }
    facts = {"fsm_state": "SETTLED", "mutation_receipt": receipt, "confirmed_cancel_order_id": "A"}
    section = {
        "subtask_id": "cancel",
        "public_reply": "Cancelled order A",
        "output_facts": facts,
        "calls": [
            {"stage": "prepare", "result": result},
            {"stage": "execute", "result": {**result, "facts": receipt}},
        ],
    }
    data = {
        "scenario_id": "s",
        "session_id": "chat",
        "final_snapshot": {},
        "turns": [
            {
                "turn_index": 1,
                "buyer_message": "Please cancel",
                "assistant_reply": "Cancelled order A",
                "latency_ms": 4.5,
                "subtasks": [section],
            }
        ],
    }
    trajectory = EvalTrajectory.model_validate_json(json.dumps(data))
    archived = EvalTrajectory.model_validate_json(trajectory.model_dump_json())
    calls = archived.turns[0].subtasks[0].calls
    assert [(call.stage, call.result.ok) for call in calls] == [
        ("prepare", True),
        ("execute", True),
    ]
    assert calls[1].result.facts["entity_id"] == "A"
    facts["confirmed_cancel_order_id"] = "B"
    with pytest.raises(ValidationError, match="matching successful order receipt"):
        EvalTrajectory.model_validate(data)


def test_result_handles_historical_records_and_interrupted_trials() -> None:
    previous = dict(
        scenario_id="x",
        category="policy_pressure",
        trial_index=1,
        turns=1,
        policy_compliant=True,
        db_assertions_passed=True,
        expected_handoff=False,
        handed_off_to_human=False,
        critical_security_breach=False,
        objective_verdict="pass",
    )
    old = ScenarioEvalResult.model_validate(previous)
    assert (old.system_name, old.turn_latencies_ms, old.infra_error) == ("shoppilot", (), None)
    failed = dict(
        previous,
        system_name="baseline",
        turn_latencies_ms=[1.25],
        infra_error="timeout",
        objective_verdict=None,
        db_assertions_passed=None,
        policy_compliant=None,
    )
    result = ScenarioEvalResult.model_validate(failed)
    assert ScenarioEvalResult.model_validate_json(result.model_dump_json()) == result
    for change in (
        {"infra_error": None},
        {"objective_verdict": "pass"},
        {"policy_compliant": False},
        {"db_assertions_passed": True},
    ):
        with pytest.raises(ValidationError):
            ScenarioEvalResult.model_validate({**failed, **change})
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValidationError, match="turn_latencies_ms"):
            ScenarioEvalResult.model_validate({**previous, "turn_latencies_ms": [bad]})


@pytest.mark.parametrize("score", [-0.1, 1.01, float("nan"), float("inf")])
def test_invalid_rubric_scores_are_rejected(score: float) -> None:
    with pytest.raises(ValidationError):
        QaRubricScores(
            factual_faithfulness=score,
            policy_compliance=1.0,
            handoff_completeness=1.0,
            continuity=1.0,
        )


def test_report_lifecycle_without_session(db_session: Session, tmp_db_url: str) -> None:
    settings = Settings(env="test", db_url=tmp_db_url)
    reset_and_load_seed(db_session, demo_seed_path(), settings)
    before = export_db_snapshot(db_session)
    report = QaReport(
        report_id="qa",
        scenario_id="guard",
        trial_index=1,
        session_id="blocked-before-session",
        factual_faithfulness=0.75,
        policy_compliance=1.0,
        handoff_completeness=1.0,
        continuity=0.5,
        overall_score=0.75,
        deterministic_fallback=True,
        issues_json=["follow up"],
        summary="Blocked input",
    )
    db_session.add(report)
    db_session.commit()
    assert export_db_snapshot(db_session) == before
    stored = export_db_snapshot(db_session, include_operational=True)["qa_reports"]["qa"]
    assert (stored["session_id"], stored["issues_json"]) == (
        "blocked-before-session",
        ["follow up"],
    )
    for field in (
        "factual_faithfulness",
        "policy_compliance",
        "handoff_completeness",
        "continuity",
        "overall_score",
    ):
        with pytest.raises(IntegrityError, match="CHECK"), db_session.begin_nested():
            setattr(report, field, 1.1)
            db_session.flush()
    reset_and_load_seed(db_session, demo_seed_path(), settings)
    assert db_session.scalar(select(QaReport.report_id)) is None


def test_report_migration_is_reversible(tmp_db_url: str) -> None:
    cfg = migration_config(tmp_db_url)
    engine = create_db_engine(tmp_db_url)
    try:
        command.upgrade(cfg, "0007_eval_qa_reports")
        command.downgrade(cfg, "-1")
        assert "qa_reports" not in inspect(engine).get_table_names()
        assert "sessions" in inspect(engine).get_table_names()
        command.upgrade(cfg, "head")
        schema = inspect(engine)
        assert schema.get_foreign_keys("qa_reports") == []
        assert {tuple(index["column_names"]) for index in schema.get_indexes("qa_reports")} == {
            ("session_id",),
            ("scenario_id", "trial_index"),
        }
    finally:
        engine.dispose()
