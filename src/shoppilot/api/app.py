from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from functools import partial
from importlib.metadata import version
from threading import RLock

from fastapi import FastAPI

from shoppilot.agents.aggregator import ModelFor
from shoppilot.api import stream
from shoppilot.api.demo import DemoRouting
from shoppilot.api.error_handlers import register_error_handlers
from shoppilot.api.routes import agent_desk, chat, debug, events, health
from shoppilot.config import Settings
from shoppilot.contracts.common import ApiErrorResponse
from shoppilot.db.session import SessionLocal, create_db_engine
from shoppilot.graphs.checkpointer import open_checkpointer
from shoppilot.graphs.runtime import ChatService, utc_now
from shoppilot.llm import ChatModelProtocol, create_chat_model
from shoppilot.multimodal import VisionEvidenceParserProtocol, create_vision_evidence_parser


def create_app(
    settings: Settings | None = None,
    chat_model: ChatModelProtocol | ModelFor | None = None,
    *,
    clock: Callable[[], datetime] = utc_now,
    vision_parser: VisionEvidenceParserProtocol | None = None,
) -> FastAPI:
    config = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_db_engine(config.db_url, echo=config.echo_sql)
        app.state.db_engine = engine
        app.state.settings = config
        app.state.scenario_now = None

        def scenario_clock() -> datetime:
            anchor: datetime | None = app.state.scenario_now
            return anchor if anchor is not None else clock()

        try:
            with open_checkpointer(config.checkpoint_db_path) as saver:
                parser = vision_parser or create_vision_evidence_parser(config)
                demo = None
                default_model = chat_model if chat_model is not None else create_chat_model(config)
                model: ChatModelProtocol | ModelFor = default_model
                if (
                    config.llm_provider == "fake"
                    and not callable(default_model)
                    and chat_model is None
                ):
                    demo = DemoRouting(
                        config, default_model, parser, partial(SessionLocal, bind=engine)
                    )
                    model = demo.for_role
                    if vision_parser is None:
                        parser = demo
                app.state.demo_routes = demo
                app.state.simulated_vision = demo is not None and vision_parser is None
                app.state.workbench_lock = RLock()
                app.state.chat_service = ChatService(
                    partial(SessionLocal, bind=engine),
                    saver,
                    model,
                    config,
                    clock=scenario_clock,
                    vision_parser=parser,
                )
                yield
        finally:
            engine.dispose()

    app = FastAPI(
        title="ShopPilot",
        version=version("shoppilot"),
        lifespan=lifespan,
        responses={500: {"model": ApiErrorResponse}},
    )
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(debug.router)
    app.include_router(chat.router)
    app.include_router(stream.router)
    app.include_router(agent_desk.router)
    app.include_router(events.router)
    return app
