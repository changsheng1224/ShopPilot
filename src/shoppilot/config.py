from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SHOPPILOT_", env_file=".env", env_file_encoding="utf-8", frozen=True
    )

    env: Literal["local", "test", "eval", "prod"] = "local"
    db_url: str = "sqlite:///shoppilot.db"
    echo_sql: bool = False


def require_resettable_env(settings: Settings) -> None:
    if settings.env not in {"local", "test", "eval"}:
        raise ShopPilotDomainError(
            ErrorCode.FORBIDDEN_ENV, f"Database reset is forbidden in {settings.env}."
        )
