import json
from pathlib import Path

import pytest
import yaml

from shoppilot.cli import main
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path


def test_verifier_ignores_application_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SHOPPILOT_ENV", "prod")
    monkeypatch.setenv("SHOPPILOT_DB_URL", "sqlite:///must-not-open.db")
    assert main(["verify-policies"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] == report["total"] == 5
    assert report["pass_rate"] == 1 and report["elapsed_ms"] >= 0
    assert {r["id"] for r in report["checks"] if r["passed"]} == {
        "T-V02-01",
        "T-V02-02",
        "T-V02-03",
        "T-V02-04",
        "T-V02-05",
    }
    assert not list(tmp_path.iterdir())


def test_guardrail_cli_is_independent_of_app_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SHOPPILOT_ENV", "prod")
    monkeypatch.setenv("SHOPPILOT_DB_URL", "sqlite:///application.db")
    monkeypatch.setenv("SHOPPILOT_CHECKPOINT_DB_PATH", str(tmp_path / "live-checkpoints.db"))
    monkeypatch.setenv("SHOPPILOT_LLM_PROVIDER", "openai_compatible")
    assert main(["verify-guardrails"]) == 0
    assert json.loads(capsys.readouterr().out)["error"] is None
    assert not list(tmp_path.iterdir())


def test_guardrail_cli_setup_failure_reports_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import tempfile

    invalid = tmp_path / "file"
    invalid.touch()
    monkeypatch.setattr(tempfile, "tempdir", str(invalid))
    assert main(["verify-guardrails"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["error"] and report["adversarial_blocked"] == 0


def test_verifier_identifies_a_failed_business_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = yaml.safe_load(builtin_seed_path(BuiltinSeed.POLICY_PRICING).read_text(encoding="utf-8"))
    black = next(sku for sku in data["skus"] if sku["sku_id"] == "black")
    black["available_stock"] = 1
    fixture = tmp_path / "changed.yaml"
    fixture.write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setattr("shoppilot.cli.builtin_seed_path", lambda seed: fixture)
    assert main(["verify-policies"]) != 0
    report = json.loads(capsys.readouterr().out)
    assert (report["passed"], report["total"], report["pass_rate"]) == (4, 5, 0.8)
    failed, = [entry for entry in report["checks"] if not entry["passed"]]
    assert failed["id"] == "T-V02-05" and failed["error"]


def test_verifier_reports_unavailable_temp_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import tempfile

    invalid = tmp_path / "file"
    invalid.touch()
    monkeypatch.setattr(tempfile, "tempdir", str(invalid))
    assert main(["verify-policies"]) != 0
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] == 0 and report["pass_rate"] == 0 and report["error"]
