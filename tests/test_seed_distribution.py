import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile


def test_installed_wheel_loads_its_own_demo_seed(tmp_path: Path) -> None:
    project = Path(__file__).resolve().parents[1]
    subprocess.run(
        ["poetry", "build", "--format", "wheel", "--output", str(tmp_path)],
        cwd=project,
        check=True,
    )
    (wheel,) = tmp_path.glob("*.whl")
    with ZipFile(wheel) as archive:
        assert "shoppilot/seeds/demo_base.yaml" in archive.namelist()
        assert not any(name.startswith("seeds/") for name in archive.namelist())

    installed = tmp_path / "installed"
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
            "--target", str(installed), str(wheel),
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
            sys.executable, "-c",
            "from shoppilot.contracts.config import load_policy_config; "
            "print(load_policy_config().model_dump_json())",
        ],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(installed)},
        check=True, capture_output=True, text=True,
    )
    assert json.loads(policy.stdout)["vip_pay_rate_bps"]["vip"] == 9500
