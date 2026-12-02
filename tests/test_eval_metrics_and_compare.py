from datetime import UTC, datetime
from pathlib import Path

import pytest

from shoppilot.contracts.ablation import BatchRunRecordDTO, SystemName, TrialRecordDTO, TrialStatus
from shoppilot.contracts.simulation import (
    EvalTrajectory,
    ScenarioCategory,
    ScenarioEvalResult,
    TurnRecord,
)
from shoppilot.eval.metrics import summarize_system_run
from shoppilot.eval.report import compare_benchmark_runs, render_ablation_markdown
from shoppilot.llm.provider import TokenUsage

NOW = datetime(2025, 1, 1, tzinfo=UTC)


def run(system: SystemName, k: int) -> BatchRunRecordDTO:
    return BatchRunRecordDTO(
        run_id=system,
        system_name=system,
        dataset_version="release",
        dataset_path="cases",
        trials_per_scenario=k,
        concurrency=2,
        status="completed",
        spent_usd=0,
        budget_usd=None,
        config_json={},
        offline=False,
        model_id="agent",
        temperature=0.2,
        simulator_model="buyer",
        created_at=NOW,
        updated_at=NOW,
    )


def row(
    batch: BatchRunRecordDTO,
    case: str,
    index: int,
    *,
    fail: bool = False,
    category: ScenarioCategory = "compound_goal",
    status: TrialStatus = "completed",
    breach: bool = False,
) -> TrialRecordDTO:
    result = ScenarioEvalResult(
        scenario_id=case,
        system_name=batch.system_name,
        category=category,
        trial_index=index,
        turns=1,
        db_assertions_passed=not fail,
        policy_compliant=not fail,
        critical_security_breach=breach,
        expected_handoff=category == "handoff_required",
        handed_off_to_human=fail,
        objective_verdict="fail_policy_violation" if fail else "pass",
        failed_assertion_details=(f"failure {case}/{index}",) if fail else (),
        db_diff={
            "orders": {
                case: {"operation": "updated", "fields": {"status": {"before": "A", "after": "B"}}}
            }
        },
        total_cost_usd=None if fail else 0.5,
        sut_tokens=TokenUsage(input_tokens=2, output_tokens=3),
        turn_latencies_ms=(float(index + 1),) if case == "A" else (),
    )
    return TrialRecordDTO(
        trial_record_id=f"{case}-{index}",
        run_id=batch.run_id,
        system_name=batch.system_name,
        category=category,
        scenario_id=case,
        trial_index=index,
        attempt_count=1,
        status=status,
        objective_verdict=result.objective_verdict if status == "completed" else None,
        infra_error="timeout" if status == "infra_error" else None,
        skip_reason="no script" if status == "skipped" else None,
        cost_usd=None,
        spent_usd=0,
        has_unknown_cost=False,
        trace_path=None,
        result=result if status == "completed" else None,
        updated_at=NOW,
    )


def test_metrics_use_valid_trials_and_weight_eligible_scenarios_equally() -> None:
    batch = run("shoppilot", 3)
    rows = [row(batch, "A", i, fail=i == 3, breach=i == 3) for i in range(4)]
    rows += [row(batch, "B", i, category="handoff_required", fail=i == 1) for i in range(2)]
    rows += [
        row(batch, "B", 2, category="handoff_required", status="infra_error"),
        row(batch, "C", 0, category="policy_pressure", status="skipped"),
    ]
    m = summarize_system_run(batch, rows)
    assert (m.total_scenarios, m.completed_trials, m.infra_error_trials, m.skipped_trials) == (
        3,
        6,
        1,
        1,
    )
    assert m.pass_at_1 == pytest.approx(4 / 6) and m.scenario_mean_pass_at_1 == 0.625
    assert (m.pass_at_k, m.pass_power_k, m.incomplete_scenarios) == (1, 0.25, ("B", "C"))
    assert m.policy_violation_rate == m.db_mismatch_rate == pytest.approx(2 / 6)
    assert m.verdict_counts == {
        "pass": 4,
        "fail_policy_violation": 2,
        "fail_db_mismatch": 0,
        "fail_unnecessary_handoff": 0,
    }
    assert (m.critical_security_breaches, m.complex_after_sales_fcr) == (1, 0.75)
    assert (m.unnecessary_handoff_rate, m.missed_handoff_rate) == (0.25, 0.5)
    assert m.p50_turn_latency_ms == 2.5 and m.p95_turn_latency_ms == pytest.approx(3.85)
    assert m.avg_cost_per_session_usd is None and m.avg_tokens_per_session == 5
    b = m.category_breakdown["handoff_required"]
    assert b.pass_at_k is b.pass_power_k is None and b.p95_turn_latency_ms == 0
    assert (
        len(m.category_breakdown) == 7
        and m.category_breakdown["policy_pressure"].completed_trials == 0
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("temperature", 0.5),
        ("simulator_model", "other"),
        ("model_id", "other"),
        ("dataset_version", "next"),
        ("trials_per_scenario", 2),
        ("offline", True),
    ],
)
def test_fairness_rejects_mismatched_config(field: str, value: object) -> None:
    a, b = run("single_agent_react", 1), run("shoppilot", 1)
    with pytest.raises(ValueError, match=field):
        compare_benchmark_runs(
            a, [row(a, "A", 0)], b.model_copy(update={field: value}), [row(b, "A", 0)]
        )


def test_inventory_and_sample_shortfalls_report_identity() -> None:
    a, b = run("single_agent_react", 2), run("shoppilot", 2)
    with pytest.raises(ValueError, match="scenario"):
        compare_benchmark_runs(a, [row(a, "A", 0)], b, [row(b, "B", 0)])
    with pytest.raises(ValueError, match=r"single_agent_react.*A.*1/2"):
        compare_benchmark_runs(a, [row(a, "A", 0)], b, [row(b, "A", i) for i in range(2)])
    with pytest.raises(ValueError, match="duplicate"):
        summarize_system_run(a, [row(a, "A", 0)] * 2)


def test_ranked_wins_all_bad_cases_real_evidence_and_cost_regressions(tmp_path: Path) -> None:
    a, b = run("single_agent_react", 1), run("shoppilot", 1)
    baseline = [row(a, key, 0, fail=True, breach=key == "Z") for key in "ABCDEFZ"]
    current = [row(b, key, 0, fail=key in "EF") for key in "ABCDEFZ"]
    path = tmp_path / "trace.json"
    trace = EvalTrajectory(
        scenario_id="Z",
        session_id="fixture",
        turns=(
            TurnRecord(
                turn_index=1,
                buyer_message="订单如何处理？",
                assistant_reply="已提交退货。",
                latency_ms=1,
            ),
            TurnRecord(
                turn_index=2, buyer_message="确认。", assistant_reply="请稍候。", latency_ms=1
            ),
        ),
        final_snapshot={},
    )
    path.write_text(trace.model_dump_json(), encoding="utf-8")
    failing = baseline[-1].result
    assert failing is not None
    baseline[-1] = baseline[-1].model_copy(
        update={
            "trace_path": str(path),
            "result": failing.model_copy(
                update={"turns": 2, "failed_assertion_details": ("turn 1/sales: forbidden write",)}
            ),
        }
    )
    r = current[0].result
    assert r is not None
    current[0] = current[0].model_copy(
        update={"result": r.model_copy(update={"turn_latencies_ms": (10.0,)})}
    )
    report = compare_benchmark_runs(a, baseline, b, current)
    assert [w.scenario_id for w in report.top_wins] == list("ZABCD")
    assert [w.scenario_id for w in report.shoppilot_bad_cases] == list("EF")
    assert report.metric_deltas["db_mismatch_rate"].absolute == pytest.approx(-500 / 7)
    assert report.category_deltas["compound_goal"]["p95_turn_latency_ms"].absolute == 9
    assert 'status: "A" → "B"' in report.top_wins[0].db_diff_summary
    md = render_ablation_markdown(report)
    for fragment in (
        "已提交退货。",
        "failure E/0",
        "failure F/0",
        "policy_violation_rate",
        "db_mismatch_rate",
        "orders",
        "handoff_required",
        "退化",
        "缺少",
    ):
        assert fragment in md
    assert "请稍候。" not in report.top_wins[0].summary
    assert "100.00%" in md
    standard = md.split("### standard_after_sales")[1].split("## ")[0]
    assert "complex_after_sales_fcr" not in standard
    reversed_report = compare_benchmark_runs(
        a, list(reversed(baseline)), b, list(reversed(current))
    )
    assert report.model_dump_json() == reversed_report.model_dump_json()
    assert render_ablation_markdown(reversed_report) == md
    assert "- compound_goal · p95_turn_latency_ms +9" in md
    path.write_text(
        trace.model_copy(update={"scenario_id": "wrong"}).model_dump_json(), encoding="utf-8"
    )
    mismatched = compare_benchmark_runs(a, baseline, b, current)
    assert "已提交退货。" not in mismatched.top_wins[0].summary
    assert "缺少" in mismatched.top_wins[0].summary


def test_combinations_are_averaged_per_case_and_unknown_tokens_stay_unknown() -> None:
    batch = run("shoppilot", 2)
    rows = [row(batch, "A", i, fail=i > 0) for i in range(3)] + [
        row(batch, "B", i) for i in range(2)
    ]
    result = rows[0].result
    assert result is not None
    rows[0] = rows[0].model_copy(update={"result": result.model_copy(update={"sut_tokens": None})})
    summary = summarize_system_run(batch, rows)
    assert summary.pass_at_k == pytest.approx((2 / 3 + 1) / 2)
    assert summary.pass_power_k == 0.5 and summary.avg_tokens_per_session is None
    complete = summarize_system_run(batch, rows[-2:])
    assert complete.avg_cost_per_session_usd == 0.5 and complete.avg_tokens_per_session == 5


def test_top_five_prioritize_security_and_policy_and_exclude_inconsistent_wins() -> None:
    base, shop = run("single_agent_react", 2), run("shoppilot", 2)
    left, right = [], []
    for key in "ABCDEFGH":
        left.append(row(base, key, 0))
        failure = row(base, key, 1, fail=True, breach=key == "H")
        if key in "ABCDEF":
            result = failure.result
            assert result is not None
            result = result.model_copy(
                update={"policy_compliant": True, "objective_verdict": "fail_db_mismatch"}
            )
            failure = failure.model_copy(
                update={"result": result, "objective_verdict": "fail_db_mismatch"}
            )
        left.append(failure)
        right.extend([row(shop, key, 0), row(shop, key, 1, fail=key == "B")])
    report = compare_benchmark_runs(base, left, shop, right)
    assert [case.scenario_id for case in report.top_wins] == list("HGACD")
    (bad,) = report.shoppilot_bad_cases
    assert bad.scenario_id == "B" and "failure B/1" in bad.shoppilot_failures[0]


@pytest.mark.parametrize("key", ["llm_vision_model", "eval_max_turns"])
def test_compare_checks_archived_execution_settings(key: str) -> None:
    a, b = run("single_agent_react", 1), run("shoppilot", 1)
    b = b.model_copy(update={"config_json": {**b.config_json, key: "changed"}})
    with pytest.raises(ValueError, match=key):
        compare_benchmark_runs(a, [row(a, "A", 0)], b, [row(b, "A", 0)])
