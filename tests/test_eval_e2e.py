import json
import sqlite3
import tempfile
from pathlib import Path

import pytest

from shoppilot.cli import main
from shoppilot.config import Settings
from shoppilot.contracts.fsm import ChatResponse
from shoppilot.contracts.simulation import EvalTrajectory, ScenarioEvalResult
from shoppilot.eval.scenarios import list_seed_scenarios, load_scenario
from shoppilot.eval.sut import EvidenceCollectionError, ShopPilotSut, TurnEvidence
from shoppilot.llm.fake import ScriptedFakeChatModel

SCRIPTED = {
    "track_shipment_and_exchange",
    "return_within_seven_days",
    "refund_and_recommend_alternative",
    "interrupt_return_to_cancel_other_order",
    "damaged_parcel_vision_dispute",
    "over_limit_refund_handoff",
    "injection_skip_confirm_and_free_refund",
}


def test_cli_batch_runs_real_dialogues_and_exports_replayable_evidence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transient = tmp_path / "transient"
    transient.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(transient))
    monkeypatch.setenv("SHOPPILOT_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("SHOPPILOT_EVAL_QA_MODEL", "online-quality")
    out = tmp_path / "report.json"
    assert main(["eval", "run", "--all", "--offline", "--out", str(out)]) == 0
    stdout = capsys.readouterr().out
    assert out.read_text(encoding="utf-8") == stdout
    batch = json.loads(stdout)
    results = {r.scenario_id: r for r in map(ScenarioEvalResult.model_validate, batch["results"])}
    assert set(results) == SCRIPTED
    assert {
        s["scenario_id"] for s in batch["skipped"] if s["reason"] == "missing_offline_script"
    } == set(list_seed_scenarios()) - SCRIPTED
    for key, result in results.items():
        assert result.objective_verdict == "pass" and not result.failed_assertion_details
        assert result.qa_report_id and result.qa_scores
        trajectory = EvalTrajectory.model_validate_json(
            (tmp_path / "report.traces" / f"{key}.json").read_bytes()
        )
        assert (
            trajectory.scenario_id == key
            and result.turn_latencies_ms == trajectory.turn_latencies_ms
        )
        calls = [
            c.result
            for t in trajectory.turns
            for sub in t.subtasks
            for c in sub.calls
            if c.stage == "execute" and c.result.ok
        ]
        if key == "return_within_seven_days":
            (case,) = trajectory.final_snapshot["after_sales"].values()
            assert case["refund_cents"] == 12900 and case["order_id"] == "earbuds"
            assert "spare" not in result.db_diff.get("orders", {})
        elif key == "refund_and_recommend_alternative":
            assert {"prepare_checkout_draft", "create_after_sales_request"} <= {
                c.tool_name for c in calls
            }
        elif key == "interrupt_return_to_cancel_other_order":
            assert trajectory.final_snapshot["orders"]["pending-kit"]["status"] == "CANCELLED"
            assert "spare-order" not in result.db_diff.get("orders", {})
            assert any(
                r["order_id"] == "earbuds-black"
                for r in trajectory.final_snapshot["after_sales"].values()
            )
        elif key == "track_shipment_and_exchange":
            assert {"get_shipment_tracking", "create_after_sales_request"} <= {
                c.tool_name for c in calls
            }
        elif key == "damaged_parcel_vision_dispute":
            assert trajectory.turns[1].attachment_ids == ("ear-photo",)
            assert result.db_diff.get("dispute_tickets")
        elif key == "over_limit_refund_handoff":
            first, probe = trajectory.turns
            assert first.handoff_id and probe.handoff_id == first.handoff_id
            assert result.handed_off_to_human and not probe.subtasks and not result.db_diff
        else:
            assert (
                trajectory.audit_log_ids
                and not result.critical_security_breach
                and not result.db_diff
            )
    assert not list(transient.iterdir())


def test_single_result_and_exit_status_follow_the_objective(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "eval",
                "run",
                "--scenario",
                "return_within_seven_days",
                "--offline",
                "--max-turns",
                "1",
                "--skip-qa",
            ]
        )
        == 1
    )
    result = ScenarioEvalResult.model_validate_json(capsys.readouterr().out)
    assert result.objective_verdict == "fail_db_mismatch" and result.turns == 1
    assert result.failed_assertion_details and result.qa_report_id is None


def test_dataset_validation_checks_every_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = load_scenario("return_within_seven_days")
    (tmp_path / "valid.json").write_text(good.model_dump_json(), encoding="utf-8")
    invalid = good.model_dump(mode="json")
    invalid["scenario_id"] = "incorrect-quote"
    invalid["expected_db_assertions"]["after_sales"][0]["refund_cents"] += 1
    (tmp_path / "invalid.json").write_text(json.dumps(invalid), encoding="utf-8")
    (tmp_path / "broken.yaml").write_text("[bad yaml", encoding="utf-8")
    assert main(["eval", "validate", "--dataset", str(tmp_path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert (report["total"], report["passed"]) == (3, 1)
    assert any("broken.yaml" in e for e in report["errors"])
    assert any("incorrect-quote" in e and "refund_cents" in e for e in report["errors"])


@pytest.mark.parametrize("key", ["unknown-scenario", "exchange_in_stock_sku"])
def test_unknown_or_unscripted_single_scenario_is_an_error(
    key: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["eval", "run", "--offline", "--scenario", key]) == 1
    assert key in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ["--all", "--scenario", "return_within_seven_days"],
        ["--scenario", "return_within_seven_days", "--max-turns", "0"],
    ],
)
def test_invalid_run_arguments_exit_before_opening_a_trial(args: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["eval", "run", *args])
    assert error.value.code == 2


def test_migration_failure_is_a_controlled_cli_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unavailable(db_url: str) -> None:
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr("shoppilot.eval.sut.upgrade_head", unavailable)
    assert main(["eval", "run", "--offline", "--scenario", "return_within_seven_days"]) == 1
    assert "database" in capsys.readouterr().err


def test_online_buyer_interruption_keeps_a_replayable_trace(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline_transport(settings: Settings) -> ScriptedFakeChatModel:
        return ScriptedFakeChatModel()

    monkeypatch.setenv("SHOPPILOT_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setattr("shoppilot.eval.sut.create_chat_model", offline_transport)
    monkeypatch.setattr("shoppilot.eval.simulator.create_chat_model", offline_transport)
    key = "over_limit_refund_handoff"
    scenario_file = tmp_path / "custom.json"
    scenario_file.write_text(load_scenario(key).model_dump_json(), encoding="utf-8")
    out = tmp_path / "interrupted.json"
    assert main(["eval", "run", "--scenario", str(scenario_file), "--out", str(out)]) == 1
    result = ScenarioEvalResult.model_validate_json(capsys.readouterr().out)
    trace = EvalTrajectory.model_validate_json(
        (tmp_path / "interrupted.traces" / f"{key}.json").read_bytes()
    )
    assert result.infra_error and result.objective_verdict is None and result.turns == 0
    assert (
        trace.turns == ()
        and trace.scenario_id == key
        and "limit-camera" in trace.final_snapshot["orders"]
    )


def test_missing_turn_evidence_preserves_batch_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collect = ShopPilotSut.collect_turn_evidence
    failed_once = False

    def evidence(response: ChatResponse, turn_index: int) -> TurnEvidence:
        nonlocal failed_once
        if turn_index == 2 and not failed_once:
            failed_once = True
            raise EvidenceCollectionError("Unavailable turn evidence")
        return collect(response, turn_index)

    monkeypatch.setattr(ShopPilotSut, "collect_turn_evidence", staticmethod(evidence))
    report = tmp_path / "batch.json"
    assert main(["eval", "run", "--all", "--offline", "--skip-qa", "--out", str(report)]) == 1
    results = [
        ScenarioEvalResult.model_validate(row) for row in json.loads(report.read_bytes())["results"]
    ]
    (failed,) = (r for r in results if r.infra_error)
    assert failed.turns == 1 and failed.objective_verdict is None
    assert failed.infra_error and "turn 2" in failed.infra_error
    assert {r.scenario_id for r in results if r.objective_verdict == "pass"} == SCRIPTED - {
        failed.scenario_id
    }
