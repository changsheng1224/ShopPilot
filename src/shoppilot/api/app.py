from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from shoppilot.api.error_handlers import register_error_handlers
from shoppilot.api.routes import debug, health
from shoppilot.config import Settings
from shoppilot.contracts.common import ApiErrorResponse
from shoppilot.db.session import create_db_engine


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_db_engine(config.db_url, echo=config.echo_sql)
        app.state.db_engine = engine
        app.state.settings = config
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title="ShopPilot",
        version="0.2.0",
        lifespan=lifespan,
        responses={500: {"model": ApiErrorResponse}},
    )
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(debug.router)
    return app
