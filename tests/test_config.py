from pathlib import Path

import pytest
from pydantic import ValidationError

from shoppilot.config import Settings, require_resettable_env
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError


@pytest.fixture
def settings_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    for field in Settings.model_fields:
        monkeypatch.delenv(f"SHOPPILOT_{field.upper()}", raising=False)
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
    assert defaults.llm_provider == "fake" and defaults.llm_api_key is None
    assert defaults.checkpoint_db_path == Path("shoppilot_checkpoints.db")
    assert (defaults.llm_timeout_seconds, defaults.llm_max_retries) == (30, 2)
    assert (defaults.max_tool_steps_per_turn, defaults.fsm_recursion_limit) == (6, 25)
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


def test_fsm_settings_from_environment(settings_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in {
        "LLM_PROVIDER": "openai_compatible",
        "LLM_BASE_URL": "https://model.example/v1",
        "LLM_API_KEY": "fixture-secret",
        "LLM_MODEL": "demo",
        "LLM_GUARD_MODEL": "review",
        "EVAL_MAX_TURNS": "8",
        "EVAL_SIMULATOR_MODEL": "buyer-model",
        "EVAL_QA_MODEL": "qa-model",
        "EVAL_INPUT_COST_PER_MILLION_USD": "0",
        "EVAL_OUTPUT_COST_PER_MILLION_USD": "2.5",
        "GUARDRAIL_MAX_INPUT_CHARS": "900",
        "GUARDRAIL_MAX_ARG_CHARS": "90",
        "GUARDRAIL_MAX_WRITES_PER_SESSION": "2",
        "GUARDRAIL_OUTPUT_MAX_REGENERATIONS": "0",
        "LLM_TIMEOUT_SECONDS": "3.5",
        "LLM_MAX_RETRIES": "0",
        "FSM_RECURSION_LIMIT": "19",
        "MAX_TOOL_STEPS_PER_TURN": "4",
        "CHECKPOINT_DB_PATH": "session.db",
    }.items():
        monkeypatch.setenv("SHOPPILOT_" + key, value)
    config = Settings()
    assert str(config.llm_base_url) == "https://model.example/v1"
    assert (config.llm_provider, config.llm_model) == ("openai_compatible", "demo")
    assert config.llm_api_key and config.llm_api_key.get_secret_value() == "fixture-secret"
    assert "fixture-secret" not in repr(config) + config.model_dump_json()
    assert (config.llm_timeout_seconds, config.llm_max_retries) == (3.5, 0)
    assert (config.max_tool_steps_per_turn, config.fsm_recursion_limit) == (4, 19)
    assert config.checkpoint_db_path == Path("session.db")
    assert (config.guardrail_max_input_chars, config.guardrail_max_arg_chars) == (900, 90)
    assert (config.guardrail_max_writes_per_session, config.guardrail_output_max_regenerations) == (
        2,
        0,
    )
    assert config.llm_guard_model == "review"
    assert (config.eval_max_turns, config.eval_simulator_model, config.eval_qa_model) == (
        8,
        "buyer-model",
        "qa-model",
    )
    assert (config.eval_input_cost_per_million_usd, config.eval_output_cost_per_million_usd) == (
        0.0,
        2.5,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("llm_timeout_seconds", 0),
        ("llm_timeout_seconds", float("inf")),
        ("llm_max_retries", -1),
        ("max_tool_steps_per_turn", True),
        ("max_tool_steps_per_turn", 1.5),
        ("max_tool_steps_per_turn", 0),
        ("fsm_recursion_limit", -1),
        ("eval_max_turns", 0),
        ("eval_input_cost_per_million_usd", -0.1),
        ("eval_output_cost_per_million_usd", float("nan")),
        ("eval_qa_model", " "),
        ("llm_provider", "fallback"),
        ("llm_guard_model", " "),
        ("guardrail_max_input_chars", 0),
        ("guardrail_max_arg_chars", False),
        ("guardrail_max_writes_per_session", 0),
        ("guardrail_output_max_regenerations", -1),
    ],
)
def test_invalid_fsm_configuration_is_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError) as invalid:
        Settings.model_validate({field: value})
    error = invalid.value.errors()[0]
    assert error["loc"] == (field,) and error["type"] != "extra_forbidden"


@pytest.mark.parametrize(
    "db_url", ["sqlite:///business store.db", "sqlite:///file:business%20store.db?uri=True"]
)
def test_checkpoint_store_cannot_alias_business_sqlite(settings_dir: Path, db_url: str) -> None:
    with pytest.raises(ValidationError, match="separate"):
        Settings(db_url=db_url, checkpoint_db_path=settings_dir / "business store.db")


def test_unknown_environment_is_rejected(
    settings_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHOPPILOT_ENV", "typo")
    with pytest.raises(ValidationError) as invalid:
        Settings()
    assert invalid.value.errors()[0]["loc"] == ("env",)
