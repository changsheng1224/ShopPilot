"""Interactive commerce console using the same turn service as the HTTP endpoint."""

import base64
import json
import sys
from functools import partial
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from shoppilot.agents.aggregator import ModelFor
from shoppilot.config import Settings, require_resettable_env
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import ChatRequest
from shoppilot.contracts.multimodal import ImageAttachment
from shoppilot.contracts.task_stack import EntryContext
from shoppilot.db.migrations import upgrade_head
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path, reset_and_load_seed
from shoppilot.db.session import SessionLocal, create_db_engine
from shoppilot.db.snapshot import diff_db_snapshots, export_db_snapshot
from shoppilot.graphs.checkpointer import open_checkpointer
from shoppilot.graphs.runtime import ChatService, utc_now
from shoppilot.llm import ChatModelProtocol, create_chat_model
from shoppilot.llm.fake import ModelRole, RoutedFakeChatModel, ScriptedStep, ScriptRoute
from shoppilot.services.queries_orders import get_user


def _chat_model(settings: Settings, script: Path | None) -> ChatModelProtocol | ModelFor:
    if script is None:
        return create_chat_model(settings)
    if settings.llm_provider != "fake":
        raise ValueError("--model-script requires SHOPPILOT_LLM_PROVIDER=fake.")
    try:
        roles = TypeAdapter(
            dict[ModelRole, list[ScriptedStep] | dict[str, list[ScriptedStep]]]
        ).validate_json(script.read_bytes(), strict=True)
    except ValidationError:
        raise ValueError(
            "--model-script must contain a JSON object mapping roles to offline steps."
        ) from None
    scripts: dict[ScriptRoute, list[ScriptedStep]] = {}
    for role, steps in roles.items():
        if isinstance(steps, list):
            scripts[role] = steps
        elif role in ("sales", "order", "after_sales", "dispute"):
            for task_id, queue in steps.items():
                scripts[(role, task_id)] = queue
        else:
            raise ValueError(f"Role {role} requires a list of steps.")
    return RoutedFakeChatModel(scripts).for_role


def _image(path: Path, limit: int) -> ImageAttachment:
    mime: dict[str, Literal["image/jpeg", "image/png", "image/webp"]] = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    kind = mime.get(path.suffix.lower())
    if kind is None:
        raise ValueError("图片须为 JPEG、PNG 或 WebP。")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError("图片大小无效。")
    return ImageAttachment(
        attachment_id=uuid4().hex,
        mime_type=kind,
        data_base64=base64.b64encode(data).decode("ascii"),
    )


def run_chat(
    user: str,
    session_id: str | None,
    scenario: Path | None,
    model_script: Path | None,
    debug_fsm: bool,
    entry: EntryContext | None = None,
    image_paths: tuple[Path, ...] = (),
) -> int:
    settings = Settings()
    if scenario is not None:
        require_resettable_env(settings)
    model = _chat_model(settings, model_script)
    attachments = tuple(_image(path, settings.vision_max_image_bytes) for path in image_paths)
    engine = create_db_engine(settings.db_url, echo=settings.echo_sql)
    sessions = partial(SessionLocal, bind=engine)
    thread = session_id if session_id is not None else uuid4().hex
    try:
        anchor = None
        if scenario is not None:
            if not scenario.exists() and str(scenario) in set(BuiltinSeed):
                scenario = builtin_seed_path(BuiltinSeed(str(scenario)))
            upgrade_head(settings.db_url)
            with sessions() as session:
                anchor = reset_and_load_seed(session, scenario, settings).anchor_time
        with sessions() as session:
            if get_user(session, user) is None:
                raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到该买家。")
        print(f"会话 {thread}")
        if anchor is not None:
            print(f"演练基准时钟 {anchor.isoformat()}")
        with open_checkpointer(settings.checkpoint_db_path) as saver:
            service = ChatService(
                sessions, saver, model, settings, clock=lambda: anchor or utc_now()
            )
            while True:
                try:
                    message = input("买家> " if sys.stdin.isatty() else "").strip()
                except EOFError:
                    return 0
                if message.lower() in {"exit", "quit"}:
                    return 0
                if not message:
                    continue
                request = ChatRequest(
                    session_id=thread,
                    user_id=user,
                    message=message,
                    attachments=attachments,
                    entry_context=entry,
                )
                attachments = ()
                entry = None
                if debug_fsm:
                    with sessions() as session:
                        before = export_db_snapshot(session, include_idempotency=True)
                try:
                    result = service.chat(request, debug_fsm=debug_fsm)
                except ShopPilotDomainError as exc:
                    if exc.error_code != ErrorCode.LLM_UNAVAILABLE or not sys.stdin.isatty():
                        raise
                    print("模型暂时不可用，请在当前会话重试。", file=sys.stderr)
                    continue
                print(result.reply, flush=True)
                if debug_fsm:
                    with sessions() as session:
                        after = export_db_snapshot(session, include_idempotency=True)
                    report = result.model_dump(mode="json", exclude={"reply"})
                    report["db_diff"] = diff_db_snapshots(before, after)
                    print(json.dumps(report, ensure_ascii=False), flush=True)
    except KeyboardInterrupt:
        print()
        return 0
    finally:
        engine.dispose()
