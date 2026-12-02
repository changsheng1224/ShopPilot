from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.request import url2pathname

from pydantic import AnyHttpUrl, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.util import asbool

from shoppilot.contracts.common import Identifier
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.guardrail import DEFAULT_GUARDRAIL_MAX_INPUT_CHARS

type UnitCost = Annotated[float, Field(ge=0, allow_inf_nan=False)]


type Temperature = Annotated[float, Field(ge=0, le=2, allow_inf_nan=False)]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SHOPPILOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        frozen=True,
        strict=True,
        hide_input_in_errors=True,
    )

    env: Literal["local", "test", "eval", "prod"] = "local"
    db_url: str = "sqlite:///shoppilot.db"
    echo_sql: bool = Field(default=False, strict=False)

    eval_benchmark_db_url: str = "sqlite:///shoppilot_eval.db"
    eval_default_trials: Annotated[int, Field(gt=0)] = 3
    eval_default_concurrency: Annotated[int, Field(gt=0)] = 4
    eval_default_budget_usd: UnitCost | None = None
    eval_max_turns: Annotated[int, Field(gt=0)] = 12
    eval_simulator_model: Identifier | None = None
    eval_qa_model: Identifier | None = None
    eval_input_cost_per_million_usd: UnitCost | None = None
    eval_output_cost_per_million_usd: UnitCost | None = None
    eval_simulator_input_cost_per_million_usd: UnitCost | None = None
    eval_simulator_output_cost_per_million_usd: UnitCost | None = None
    eval_qa_input_cost_per_million_usd: UnitCost | None = None
    eval_qa_output_cost_per_million_usd: UnitCost | None = None

    llm_provider: Literal["openai_compatible", "fake"] = "fake"
    llm_base_url: AnyHttpUrl | None = None
    llm_model: Identifier | None = None
    llm_temperature: Temperature | None = None
    llm_vision_model: Identifier | None = None
    vision_confidence_threshold: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] = 0.75
    vision_max_image_bytes: Annotated[int, Field(gt=0)] = 5 * 1024 * 1024
    max_open_task_frames: Annotated[int, Field(gt=0)] = 5
    handoff_max_consecutive_clarifies: Annotated[int, Field(gt=0)] = 2
    handoff_sentiment_appease_turns: Annotated[int, Field(ge=0)] = 1
    desk_api_token: SecretStr | None = Field(default=None, exclude=True, repr=False)
    events_api_token: SecretStr | None = Field(default=None, exclude=True, repr=False)
    suspended_confirm_ttl_seconds: Annotated[int, Field(gt=0)] = 1800
    max_parallel_subtasks: Annotated[int, Field(gt=0)] = 4
    llm_guard_model: Identifier | None = None
    llm_api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    llm_timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 30.0
    llm_max_retries: Annotated[int, Field(ge=0)] = 2
    max_tool_steps_per_turn: Annotated[int, Field(gt=0)] = 6
    fsm_recursion_limit: Annotated[int, Field(gt=0)] = 25
    guardrail_max_input_chars: Annotated[int, Field(gt=0)] = DEFAULT_GUARDRAIL_MAX_INPUT_CHARS
    guardrail_max_arg_chars: Annotated[int, Field(gt=0)] = 500
    guardrail_max_writes_per_session: Annotated[int, Field(gt=0)] = 3
    guardrail_output_max_regenerations: Annotated[int, Field(ge=0, le=1)] = 1
    checkpoint_db_path: Path = Field(default=Path("shoppilot_checkpoints.db"), strict=False)

    @property
    def effective_simulator_model(self) -> str | None:
        return self.eval_simulator_model or self.llm_model

    @model_validator(mode="after")
    def separate_checkpoint_database(self) -> Self:
        if not self.db_url.startswith("sqlite"):
            return self
        url = make_url(self.db_url)
        filename = url.database
        if not filename or filename == ":memory:":
            return self
        if filename.startswith("file:") and asbool(url.query.get("uri")):
            if url.query.get("mode") == "memory" or filename == "file::memory:":
                return self
            filename = url2pathname(filename.removeprefix("file:"))
        if Path(filename).resolve() == self.checkpoint_db_path.resolve():
            raise ValueError("Checkpoint storage must be separate from the commerce database.")
        return self


def require_resettable_env(settings: Settings) -> None:
    if settings.env not in {"local", "test", "eval"}:
        raise ShopPilotDomainError(
            ErrorCode.FORBIDDEN_ENV, f"Database reset is forbidden in {settings.env}."
        )
