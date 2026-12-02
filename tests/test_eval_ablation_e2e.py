import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from shutil import copyfile

import pytest

from shoppilot.cli import main
from shoppilot.contracts.ablation import AblationComparisonReport, BenchmarkDatasetManifest
from shoppilot.eval.scenarios import DatasetValidation


def cli(root: Path, *args: str, code: int = 0) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [sys.executable, "-m", "shoppilot.cli", "eval", *args],
        cwd=root,
        env={
            **os.environ,
            "PYTHONUTF8": "1",
            "SHOPPILOT_LLM_PROVIDER": "fake",
            "SHOPPILOT_DB_URL": "sqlite:///commerce.db",
        },
        capture_output=True,
        encoding="utf-8",
        timeout=240,
    )
    assert result.returncode == code, (result.stdout, result.stderr)
    return result


def test_generated_dataset_validates_and_detects_manifest_tampering(tmp_path: Path) -> None:
    manifest = BenchmarkDatasetManifest.model_validate_json(
        cli(tmp_path, "generate-scenarios", "--out", "cases").stdout
    )
    assert manifest.total_scenarios == 108 and len(manifest.category_counts) == 7
    directory = tmp_path / "cases"
    assert (
        DatasetValidation.model_validate_json(
            cli(tmp_path, "validate-scenarios", "--dataset", "cases").stdout
        ).passed
        == 108
    )
    next(directory.glob("*.yaml")).unlink()
    invalid = DatasetValidation.model_validate_json(
        cli(tmp_path, "validate-scenarios", "--dataset", "cases", code=1).stdout
    )
    assert invalid.errors and invalid.total == 107


def test_offline_comparison_resume_and_incomplete_matrix(tmp_path: Path) -> None:
    seed = Path(__file__).resolve().parents[1] / "datasets/tau_scenarios/seed"
    root = tmp_path / "cases"
    scripts = root / "offline_scripts"
    scripts.mkdir(parents=True)
    cases = ("over_limit_refund_handoff", "return_within_seven_days")
    for key in cases:
        copyfile(seed / f"{key}.yaml", root / f"{key}.yaml")
        copyfile(seed / "offline_scripts" / f"{key}.json", scripts / f"{key}.json")
    db = ("--db", "control.db")
    args = (
        "benchmark",
        "--system",
        "both",
        "--trials",
        "2",
        "--concurrency",
        "2",
        "--dataset",
        "cases",
        "--offline",
        "--skip-qa",
        *db,
    )
    result = cli(tmp_path, *args, "--out", "runs.json")
    runs = json.loads(result.stdout)["runs"]
    assert json.loads((tmp_path / "runs.json").read_text(encoding="utf-8"))["runs"] == runs
    shop, base = runs
    assert [r["system_name"] for r in runs] == ["shoppilot", "single_agent_react"]
    assert shop["run_id"] != base["run_id"]
    for run in runs:
        assert f"run_id={run['run_id']} 0/4" in result.stderr
        assert f"run_id={run['run_id']} 4/4" in result.stderr
        status = json.loads(cli(tmp_path, "status", run["run_id"], *db).stdout)
        assert status["trial_counts"] == {"completed": 4} and status == run
    assert all(r["summary"]["completed_trials"] == 4 and r["status"] == "completed" for r in runs)
    assert shop["summary"]["verdict_counts"]["pass"] == 4
    assert 0 < base["summary"]["verdict_counts"]["pass"] < 4

    compare = ("compare", base["run_id"], shop["run_id"], *db)
    md = cli(tmp_path, *compare, "--out", "report.md").stdout.strip()
    assert md == (tmp_path / "report.md").read_text(encoding="utf-8").strip() and cases[0] in md
    report = AblationComparisonReport.model_validate_json(
        cli(tmp_path, *compare, "--format", "json").stdout
    )
    assert report.top_wins[0].scenario_id == cases[0] and report.top_wins[0].baseline_trace_path
    with closing(sqlite3.connect(tmp_path / "control.db")) as conn:

        def ledger() -> list[tuple[object, ...]]:
            return conn.execute(
                "SELECT trial_record_id, attempt_count, spent_usd, updated_at "
                "FROM eval_trial_records ORDER BY trial_record_id"
            ).fetchall()

        before = ledger()
        cli(tmp_path, "resume", base["run_id"], "--offline", *db)
        assert ledger() == before
    assert not list(tmp_path.rglob("shoppilot-trial-*")) and not list(
        tmp_path.rglob("checkpoint.db")
    )

    (scripts / f"{cases[1]}.json").unlink()
    path = scripts / f"{cases[0]}.json"
    script = json.loads(path.read_text(encoding="utf-8"))
    del script["baseline_steps"]
    path.write_text(json.dumps(script), encoding="utf-8")
    shop, base = json.loads(cli(tmp_path, *args).stdout)["runs"]
    assert shop["skip_reasons"] == {"missing_offline_script": 2}
    assert base["skip_reasons"] == {"missing_offline_script": 2, "missing_baseline_steps": 2}
    error = cli(tmp_path, "compare", base["run_id"], shop["run_id"], *db, code=1)
    assert cases[1] in error.stderr and "0/2" in error.stderr
    stopped = cli(tmp_path, *args, "--budget-usd", "0", code=1)
    paused = json.loads(stopped.stdout)["runs"]
    assert f"shoppilot-cli eval resume {paused[0]['run_id']} --db" in stopped.stderr
    assert paused[0]["status"] == "paused_budget" and paused[1]["status"] == "completed"
    cleared = cli(tmp_path, "resume", paused[0]["run_id"], "--clear-budget", *db)
    assert json.loads(cleared.stdout)["runs"][0]["budget_usd"] is None
    cli(tmp_path, *args, "--budget-usd", "nan", code=2)


def test_interrupt_after_creation_prints_a_resumable_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "cases"
    dataset.mkdir()
    seed = Path(__file__).resolve().parents[1] / "datasets/tau_scenarios/seed"
    copyfile(seed / "return_within_seven_days.yaml", dataset / "case.yaml")
    db = str(tmp_path / "control.db")

    def interrupt(workspace: Path) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("shoppilot.eval.batch_runner._trial_workspace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        main(
            [
                "eval",
                "benchmark",
                "--system",
                "shoppilot",
                "--offline",
                "--db",
                db,
                "--dataset",
                str(dataset),
                "--trials",
                "1",
            ]
        )
    output = capsys.readouterr()
    assert output.out == ""
    with closing(sqlite3.connect(db)) as conn:
        (run_id,) = conn.execute("SELECT run_id FROM eval_batch_runs").fetchone()
    assert f"shoppilot-cli eval resume {run_id} --db '{db}'" in output.err
    assert main(["eval", "status", run_id, "--db", db]) == 0
    assert json.loads(capsys.readouterr().out)["trial_counts"] == {"pending": 1}
