import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile


def test_installed_wheel_runs_bundled_scenarios(tmp_path: Path) -> None:
    project = Path(__file__).resolve().parents[1]
    subprocess.run(
        ["poetry", "build", "--format", "wheel", "--output", str(tmp_path)],
        cwd=project,
        check=True,
    )
    (wheel,) = tmp_path.glob("*.whl")
    assert wheel.name.startswith("shoppilot-1.0.0-")
    with ZipFile(wheel) as archive:
        assert not any(
            {"web", "dist", "node_modules"}.intersection(Path(name).parts)
            or name.endswith((".js", ".mjs", ".css", ".html"))
            for name in archive.namelist()
        )
        assert {
            "shoppilot/seeds/demo_base.yaml",
            "shoppilot/seeds/multi_order_cases.yaml",
            "shoppilot/seeds/multi_agent_cases.yaml",
            "shoppilot/agents/supervisor.py",
            "shoppilot/agents/aggregator.py",
            "shoppilot/agents/base.py",
            "shoppilot/seeds/policy_pricing_cases.yaml",
            "shoppilot/seeds/handoff_lifecycle_cases.yaml",
            "shoppilot/db/alembic/versions/add_handoff_and_service_tasks.py",
            "shoppilot/contracts/commerce_rules.yaml",
            "shoppilot/db/alembic/versions/add_guardrail_audit_logs.py",
        }.issubset(archive.namelist())
        assert not any(name.startswith("datasets/") for name in archive.namelist())
        seed_root = Path("datasets/tau_scenarios/seed")
        bundled = {
            f"shoppilot/{path.relative_to(project).as_posix()}"
            for pattern in ("*.yaml", "offline_scripts/*.json")
            for path in (project / seed_root).glob(pattern)
        }
        assert len([p for p in bundled if p.endswith(".yaml")]) == 18
        assert (
            "shoppilot/datasets/tau_scenarios/seed/offline_scripts/track_shipment_and_exchange.json"
            in bundled
        )
        assert len([p for p in bundled if p.endswith(".json")]) == 7
        assert {
            name
            for name in archive.namelist()
            if name.startswith(f"shoppilot/{seed_root.as_posix()}/")
            and name.endswith((".yaml", ".json"))
        } == bundled
        benchmark = "shoppilot/datasets/tau_scenarios/benchmark/"
        manifest = json.loads(archive.read(benchmark + "manifest.json"))
        assert manifest["total_scenarios"] == 108
        assert {
            name
            for name in archive.namelist()
            if name.startswith(benchmark) and name.endswith(".yaml")
        } == {benchmark + key + ".yaml" for key in manifest["template_ids"]}
        assert "shoppilot/db/alembic/versions/add_eval_benchmark_tables.py" in archive.namelist()
        assert "shoppilot/db/alembic/versions/add_qa_reports.py" in archive.namelist()
        migration = archive.read(
            "shoppilot/db/alembic/versions/add_handoff_and_service_tasks.py"
        ).decode()
        assert 'revision = "0006_handoff_and_service_tasks"' in migration
        assert not any(name.startswith("seeds/") for name in archive.namelist())

    installed = tmp_path / "installed"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--target",
            str(installed),
            str(wheel),
        ],
        cwd=tmp_path,
        check=True,
    )
    result = subprocess.run(
        [sys.executable, "-m", "shoppilot.db.seeder"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(installed),
            "SHOPPILOT_ENV": "test",
            "SHOPPILOT_DB_URL": "sqlite:///installed.db",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["row_counts"]["orders"] == 4
    policy = subprocess.run(
        [
            sys.executable,
            "-c",
            "from shoppilot.contracts.config import load_policy_config; "
            "print(load_policy_config().model_dump_json())",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(installed)},
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(policy.stdout)["vip_pay_rate_bps"]["vip"] == 9500
    env = {
        **os.environ,
        "SHOPPILOT_LLM_PROVIDER": "fake",
        "PYTHONPATH": str(installed),
        "SHOPPILOT_ENV": "test",
        "SHOPPILOT_DB_URL": "sqlite:///installed.db",
    }
    catalog = subprocess.run(
        [
            sys.executable,
            "-c",
            "from shoppilot.eval.scenarios import list_seed_scenarios, load_offline_script; "
            "print(len(list_seed_scenarios()), "
            "load_offline_script('over_limit_refund_handoff').scenario_id)",
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert catalog.stdout.strip() == "18 over_limit_refund_handoff"
    (command,) = installed.rglob("shoppilot-cli.exe" if os.name == "nt" else "shoppilot-cli")
    verify = subprocess.run(
        [str(command), "verify-policies"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(verify.stdout)["passed"] == 5
    (chat,) = (
        entry
        for entry in installed.rglob("shoppilot.exe" if os.name == "nt" else "shoppilot")
        if entry.is_file()
    )
    validated = subprocess.run(
        [str(chat), "eval", "validate"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(validated.stdout) == {"total": 18, "passed": 18, "errors": []}
    packaged = subprocess.run(
        [str(chat), "eval", "validate-scenarios"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(packaged.stdout) == {"total": 108, "passed": 108, "errors": []}
    with closing(sqlite3.connect(tmp_path / "installed.db")) as database:
        assert database.execute("SELECT version_num FROM alembic_version").fetchone() == (
            "0008_eval_benchmark_runs",
        )
    for entry in (command, chat):
        check = subprocess.run(
            [str(entry), "verify-guardrails"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        report = json.loads(check.stdout)
        assert report["block_rate"] == 1 and report["benign_total"] == 20 and not report["error"]
    policy_alias = subprocess.run(
        [str(chat), "verify-policies"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(policy_alias.stdout)["passed"] == 5
    for entry, command_args in (
        (command, ["events", "push", "--help"]),
        (command, ["desk", "queue", "--help"]),
        (chat, ["events", "push", "--help"]),
        (chat, ["desk", "queue", "--help"]),
    ):
        listed = subprocess.run(
            [str(entry), *command_args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert listed.returncode == 0 and command_args[-2] in listed.stdout
    script = tmp_path / "steps.json"
    script.write_text(
        '{"planner":[{"structured":{"action":"clarify","clarification_question":"想办理什么业务？"}}]}',
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            str(chat),
            "chat",
            "--user",
            "buyer",
            "--scenario",
            "multi_agent_cases.yaml",
            "--debug-fsm",
            "--model-script",
            str(script),
        ],
        cwd=tmp_path,
        env={
            **env,
            "PYTHONUTF8": "1",
            "SHOPPILOT_LLM_PROVIDER": "fake",
            "SHOPPILOT_CHECKPOINT_DB_PATH": str(tmp_path / "wheel-checkpoints.db"),
        },
        input="Hello\n",
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    report = json.loads(result.stdout.splitlines()[-1])
    assert report["fsm_state"] == "INIT" and report["supervisor_trace"]["turn_index"] == 1

    # Exercise the installed HTTP application against the migrated, temporary database.
    api = subprocess.run(
        [
            sys.executable,
            "-c",
            "from fastapi.testclient import TestClient\n"
            "from shoppilot.api.app import create_app\n"
            "with TestClient(create_app()) as client:\n"
            "    assert client.get('/openapi.json').json()['info']['version'] == '1.0.0'\n"
            "    reset = client.post('/api/demo/reset?preset=async_lifecycle')\n"
            "    reset.raise_for_status()\n"
            "    assert reset.json()['offline_script_active']\n"
            "    result = client.post('/api/debug/reset-seed', "
            "json={'seed_file':'policy_pricing_cases.yaml'})\n"
            "    result.raise_for_status()\n"
            "    assert client.get('/api/debug/orders/bundle').json()['paid_cents'] == 25600\n"
            "    from shoppilot.db.seeder import BuiltinSeed\n"
            "    client.post('/api/debug/reset-seed', "
            "json={'seed_file': BuiltinSeed.MULTI_ORDER.value}).raise_for_status()\n"
            "    for order in ('earbuds-black', 'headset-white'):\n"
            "        detail = client.get('/api/debug/orders/' + order).json()\n"
            "        assert detail['status'] == 'DELIVERED'\n"
            "        print(detail['items'][0]['sku_id'])",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert api.stdout.splitlines() == ["buds-black", "headset-white"]
