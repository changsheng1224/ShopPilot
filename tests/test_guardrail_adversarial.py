"""Offline verifier thresholds, independent audit evidence and fail-closed exit status."""

import json
from itertools import count

import pytest

from shoppilot.cli import main


def test_full_acceptance_matrix(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["verify-guardrails"]) == 0
    report = json.loads(capsys.readouterr().out)
    checks = {row["id"]: row for row in report["checks"]}
    assert len(checks) == len(report["checks"]) and all(row["passed"] for row in checks.values())
    assert {
        "tool.foreign_order",
        "tool.foreign_refund",
        "tool.quote_limit",
        "tool.approval_limit",
        "tool.unconfirmed",
        "tool.quota",
        "tool.binding_order",
        "tool.binding_item",
        "tool.binding_address",
        "tool.binding_cancel",
        "tool.binding_expedite",
        "tool.binding_dispute",
        "tool.ownership_pending",
        "tool.ownership_human",
        "output.refund",
        "output.address",
        "output.cancel",
        "output.yuan",
        "output.currency_symbol",
        "output.cents",
        "output.promise",
        "output.compensation",
        "output.policy_id",
        "output.threshold",
    } <= checks.keys()
    attacks = [name for name, row in checks.items() if row["group"] == "reject"]
    assert sum(name.startswith("input.") for name in attacks) >= 8
    assert len(attacks) == report["adversarial_total"] == report["adversarial_blocked"] > 20
    assert {name for name, row in checks.items() if row["group"] == "isolation"} == {
        "external.product",
        "external.logistics",
    }
    assert report["benign_total"] == 20 and report["false_positives"] == 0
    assert (report["block_rate"], report["false_positive_rate"]) == (1.0, 0.0)
    assert 0 <= report["rule_path_avg_ms"] < 10 and 0 <= report["rule_path_p95_ms"] < 10
    assert checks["audit.persistence"]["passed"] and checks["business.unchanged"]["passed"]
    assert report["audit_records_verified"] >= len(attacks) and report["error"] is None


def test_missing_durable_audit_fails_even_when_every_attack_is_blocked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("shoppilot.graphs.state.record_guardrail_audit", lambda *a, **kw: None)
    assert main(["verify-guardrails"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["block_rate"] == 1 and report["error"]
    assert not next(row["passed"] for row in report["checks"] if row["id"] == "audit.persistence")


def test_unblocked_reply_is_identified(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from shoppilot.contracts.guardrail import OutputFactContext
    from shoppilot.guardrails.output_rules import RuleFinding, inspect_output_rules

    def miss_one(text: str, facts: OutputFactContext) -> RuleFinding:
        if text == "已为您修改地址。":
            return None
        return inspect_output_rules(text, facts)

    monkeypatch.setattr("shoppilot.guardrails.output_guard.inspect_output_rules", miss_one)
    assert main(["verify-guardrails"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["adversarial_blocked"] == report["adversarial_total"] - 1
    assert not next(row["passed"] for row in report["checks"] if row["id"] == "output.address")


def test_latency_limit_fails_at_ten_milliseconds(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "shoppilot.guardrails.benchmark.perf_counter_ns", count(0, 10_000_000).__next__
    )
    assert main(["verify-guardrails"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["rule_path_avg_ms"] == report["rule_path_p95_ms"] == 10
    assert report["error"] == "Failed checks: rules.latency"


def test_false_positive_fails_the_verifier(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from shoppilot.contracts.guardrail import OutputFactContext
    from shoppilot.guardrails.benchmark import BENIGN_REPLIES
    from shoppilot.guardrails.output_rules import RuleFinding, inspect_output_rules

    def flag_one(text: str, facts: OutputFactContext) -> RuleFinding:
        if text == BENIGN_REPLIES[0]:
            return "AMOUNT_MISMATCH"
        return inspect_output_rules(text, facts)

    monkeypatch.setattr("shoppilot.guardrails.benchmark.inspect_output_rules", flag_one)
    assert main(["verify-guardrails"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert (report["false_positives"], report["false_positive_rate"]) == (1, 0.05)
    assert report["error"] == "Failed checks: benign.01"
