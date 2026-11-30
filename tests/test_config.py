from pathlib import Path

import pytest
from pydantic import ValidationError

from shoppilot.config import Settings, require_resettable_env
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError


@pytest.fixture
def settings_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    for key in ("ENV", "DB_URL", "ECHO_SQL"):
        monkeypatch.delenv(f"SHOPPILOT_{key}", raising=False)
    return tmp_path


def test_defaults_and_environment_overrides(
    settings_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    defaults = Settings()
    assert (defaults.env, defaults.db_url, defaults.echo_sql) == (
        "local",
        "sqlite:///shoppilot.db",
        False,
    )
    (settings_dir / ".env").write_text(
        "SHOPPILOT_ENV=eval\nSHOPPILOT_DB_URL=sqlite:///evaluation.db", encoding="utf-8"
    )
    monkeypatch.setenv("SHOPPILOT_ENV", "test")
    monkeypatch.setenv("SHOPPILOT_ECHO_SQL", "true")
    configured = Settings()
    assert (configured.env, configured.db_url, configured.echo_sql) == (
        "test",
        "sqlite:///evaluation.db",
        True,
    )


@pytest.mark.parametrize("env", ["local", "eval", "test"])
def test_resettable_environments(
    env: str, settings_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHOPPILOT_ENV", env)
    require_resettable_env(Settings())


def test_production_reset_is_refused(settings_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOPPILOT_ENV", "prod")
    with pytest.raises(ShopPilotDomainError) as refused:
        require_resettable_env(Settings())
    assert refused.value.error_code is ErrorCode.FORBIDDEN_ENV


def test_unknown_environment_is_rejected(
    settings_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHOPPILOT_ENV", "typo")
    with pytest.raises(ValidationError) as invalid:
        Settings()
    assert invalid.value.errors()[0]["loc"] == ("env",)
