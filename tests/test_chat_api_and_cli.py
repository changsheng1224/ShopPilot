"""HTTP, persistence and console contracts for multi-turn after-sales chat."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier, Event

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy.engine import make_url
from test_after_sales_e2e import case_model, case_script

from shoppilot.api.app import create_app
from shoppilot.cli import main
from shoppilot.config import Settings
from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.fsm import ChatResponse, ConfirmationDecision, ConfirmationSnapshot
from shoppilot.contracts.tools import ToolResult
from shoppilot.db.migrations import upgrade_head
from shoppilot.db.seeder import demo_seed_path
from shoppilot.graphs import nodes
from shoppilot.graphs.state import Visit
from shoppilot.llm import AssistantReply, ToolCallProposal
from shoppilot.llm.fake import ScriptedFakeChatModel, ScriptedStep
from shoppilot.llm.provider import Messages

RESET = "/api/debug/reset-seed"
SEED = {"seed_file": "demo_base.yaml"}
ANCHOR = datetime(2026, 1, 15, 12, tzinfo=UTC)
LATE = datetime(2028, 1, 1, tzinfo=UTC)
REQUEST = {"session_id": "case", "user_id": "buyer", "message": "耳机损坏，请退货"}
CONFIRM = {**REQUEST, "message": "确认"}
CHAT = "/api/chat"
DEBUG = CHAT + "?debug_fsm=true"


def script() -> list[ScriptedStep]:
    def call(name: str, **args: str | int | list[str]) -> ToolCallProposal:
        return ToolCallProposal.model_validate({"name": name, "id": name, "args": args})

    claim = {"order_id": "recent-delivery", "item_id": "recent-headset", "reason_code": "DAMAGED"}
    return [
        ScriptedStep(structured={**claim, "reason": "耳机损坏", "intent": "RETURN_REFUND"}),
        ScriptedStep(tool_calls=(call("get_order_detail", order_id=claim["order_id"]),)),
        ScriptedStep(
            tool_calls=(
                call("check_after_sales_eligibility", **claim, action_type="RETURN_REFUND"),
                call(
                    "calculate_refund_quote",
                    order_id=claim["order_id"],
                    item_ids=[claim["item_id"]],
                    reason_code="DAMAGED",
                ),
            )
        ),
        ScriptedStep(structured={"action": "confirm"}),
        ScriptedStep(
            tool_calls=(
                call(
                    "create_after_sales_request",
                    **claim,
                    reason="耳机损坏",
                    after_sales_type="RETURN_REFUND",
                    refund_cents=10000,
                    shipping_refund_cents=0,
                ),
            )
        ),
    ]


@pytest.fixture
def config(tmp_db_url: str, tmp_path: Path) -> Settings:
    upgrade_head(tmp_db_url)
    return Settings(env="test", db_url=tmp_db_url, checkpoint_db_path=tmp_path / "checkpoint.db")


def test_http_restart_ownership_receipt_and_handle_release(config: Settings) -> None:
    with TestClient(create_app(config, case_model(script()[:3]), clock=lambda: LATE)) as web:
        assert web.post(RESET, json=SEED).is_success
        assert web.post(CHAT, json={**REQUEST, "message": " "}).status_code == 422
        unknown = web.post(CHAT, json={**REQUEST, "user_id": "missing"})
        assert unknown.status_code == 404
        card = web.post(DEBUG, json=REQUEST)
        assert card.is_success, card.text
        response = ChatResponse.model_validate(card.json())
        assert (
            response.fsm_state == "AWAITING_USER_CONFIRM"
            and response.trace
            and response.trace.turn_index == 1
        )
        quote = next(
            c.result
            for n in response.trace.nodes
            for c in n.calls
            if c.result.tool_name == "calculate_refund_quote"
        )
        assert datetime.fromisoformat(str(quote.facts["quoted_at"])) == ANCHOR
        foreign = web.post(DEBUG, json={**CONFIRM, "user_id": "member"})
        assert foreign.status_code == 404 and foreign.json() == unknown.json()
    with TestClient(create_app(config, case_model(script()[3:], 2), clock=lambda: ANCHOR)) as web:
        settled = web.post(CHAT, json=CONFIRM)
        assert settled.is_success and "trace" not in settled.json()
        accepted = ChatResponse.model_validate(settled.json())
        assert accepted.fsm_state == "SETTLED" and accepted.entity_id
        detail = web.get("/api/debug/orders/recent-delivery").json()
        assert [row["after_sales_id"] for row in detail["after_sales"]] == [accepted.entity_id]
        terminal = ChatResponse.model_validate(web.post(DEBUG, json=CONFIRM).json())
        assert terminal.allowed_tools == () and terminal.trace and terminal.trace.turn_index == 3
    config.checkpoint_db_path.unlink()
    database = make_url(config.db_url).database
    assert database is not None
    Path(database).unlink()


def test_cli_pipe_uses_scenario_time_and_reports_writes(tmp_path: Path, config: Settings) -> None:
    model_file = tmp_path / "steps.json"
    blocked = ScriptedStep(
        tool_calls=(
            ToolCallProposal(
                name="get_order_detail", args={"order_id": "recent-delivery"}, id="early"
            ),
        )
    )
    model_file.write_bytes(case_script([blocked, *script()], 3))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "shoppilot.cli",
            "chat",
            "--user",
            "buyer",
            "--scenario",
            "demo_base.yaml",
            "--session",
            "cli-session",
            "--debug-fsm",
            "--model-script",
            str(model_file),
        ],
        cwd=tmp_path,
        input="查单\n退货\n确认\nexit\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        env={
            **os.environ,
            "PYTHONUTF8": "1",
            "SHOPPILOT_ENV": "test",
            "SHOPPILOT_LLM_PROVIDER": "fake",
            "SHOPPILOT_DB_URL": config.db_url,
            "SHOPPILOT_CHECKPOINT_DB_PATH": str(config.checkpoint_db_path),
        },
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "2026-01-15T12:00:00" in result.stdout and "cli-session" in result.stdout
    reports = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert [r["fsm_state"] for r in reports] == ["INIT", "AWAITING_USER_CONFIRM", "SETTLED"]
    assert (
        reports[0]["trace"]["nodes"][0]["calls"][0]["result"]["error_code"]
        == "TOOL_NOT_ALLOWED_IN_STATE"
    )
    assert (
        reports[0]["db_diff"] == reports[1]["db_diff"] == {} and reports[2]["allowed_tools"] == []
    )
    assert any(
        c["result"]["ok"] and c["result"]["tool_name"] == "create_after_sales_request"
        for n in reports[2]["trace"]["nodes"]
        for c in n["calls"]
    )
    assert len(reports[2]["db_diff"]["after_sales"]) == 1


def test_reset_clock_changes_only_after_commit(
    config: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Keep the stored commerce facts, restart without a published scenario clock.
    with TestClient(create_app(config)) as web:
        assert web.post(RESET, json=SEED).is_success
    for env in ("test", "prod"):
        app = create_app(
            config.model_copy(update={"env": env}),
            case_model(script()[:3]),
            clock=lambda: LATE,
        )
        with TestClient(app) as web:
            if env == "prod":
                assert web.post(RESET, json=SEED).status_code == 403
            expired = ChatResponse.model_validate(
                web.post(DEBUG, json={**REQUEST, "session_id": env}).json()
            )
            assert expired.fsm_state == "INIT" and expired.trace
            assert (
                expired.trace.nodes[-1].calls[0].result.facts["policy_rule_id"]
                == "RETURN_WINDOW_EXPIRED"
            )
    scenario = tmp_path / "scenario.yaml"
    first = demo_seed_path().read_text(encoding="utf-8")
    scenario.write_text(
        first.replace("2026-01-15T12:00:00Z", "2026-02-15T12:00:00Z"), encoding="utf-8"
    )
    app = create_app(config, case_model(script()[:3] * 2, 2), clock=lambda: LATE)
    with TestClient(app, raise_server_exceptions=False) as web:
        assert web.post(RESET, json=SEED).is_success
        monkeypatch.setattr(
            "shoppilot.api.routes.debug.builtin_seed_path", lambda _: tmp_path / "missing.yaml"
        )
        assert web.post(RESET, json=SEED).status_code == 500
        for key, expected in [
            ("after-failure", ANCHOR),
            ("replacement", datetime(2026, 2, 15, 12, tzinfo=UTC)),
        ]:
            if key == "replacement":
                monkeypatch.setattr(
                    "shoppilot.api.routes.debug.builtin_seed_path", lambda _: scenario
                )
                assert web.post(RESET, json=SEED).is_success
            card = ChatResponse.model_validate(
                web.post(DEBUG, json={**REQUEST, "session_id": key}).json()
            )
            assert card.fsm_state == "AWAITING_USER_CONFIRM" and card.trace
            quote = next(
                c.result
                for n in card.trace.nodes
                for c in n.calls
                if c.result.tool_name == "calculate_refund_quote"
            )
            assert datetime.fromisoformat(str(quote.facts["quoted_at"])) == expected


def test_session_lock_serializes_confirmations_across_services(config: Settings) -> None:
    confirming, release, waiting = Event(), Event(), Event()

    class HoldConfirmation(ScriptedFakeChatModel):
        def invoke(
            self, messages: Messages, *, response_schema: type[BaseModel] | None = None
        ) -> AssistantReply:
            if response_schema is ConfirmationDecision:
                confirming.set()
                assert release.wait(10)
            return super().invoke(messages, response_schema=response_schema)

    app = create_app(config, case_model(HoldConfirmation(script()), 2), clock=lambda: ANCHOR)
    other = create_app(config, case_model([]), clock=lambda: ANCHOR)
    with TestClient(app) as first, TestClient(other) as second, ThreadPoolExecutor(2) as workers:
        assert first.post(RESET, json=SEED).is_success
        assert first.post(CHAT, json=REQUEST).is_success

        def confirm_again() -> ChatResponse:
            waiting.set()
            return ChatResponse.model_validate(second.post(DEBUG, json=CONFIRM).json())

        one = workers.submit(first.post, DEBUG, json=CONFIRM)
        assert confirming.wait(10)
        two = workers.submit(confirm_again)
        try:
            assert waiting.wait(10)
            with pytest.raises(TimeoutError):
                two.result(timeout=0.25)
        finally:
            release.set()
        results = [ChatResponse.model_validate(one.result().json()), two.result()]
        assert [r.trace.turn_index for r in results if r.trace] == [2, 3]
        assert results[1].trace and [n.fsm_state for n in results[1].trace.nodes] == ["SETTLED"]
        assert results[0].entity_id == results[1].entity_id
        rows = first.get("/api/debug/orders/recent-delivery").json()["after_sales"]
        assert len(rows) == 1 and rows[0]["after_sales_id"] == results[0].entity_id


def test_distinct_sessions_can_run_at_the_same_time(config: Settings) -> None:
    both = Barrier(2)

    class Rendezvous(ScriptedFakeChatModel):
        def invoke(
            self, messages: Messages, *, response_schema: type[BaseModel] | None = None
        ) -> AssistantReply:
            both.wait(timeout=10)
            return super().invoke(messages, response_schema=response_schema)

    with TestClient(
        create_app(
            config, case_model(Rendezvous([ScriptedStep(structured={}) for _ in range(2)]), 2)
        )
    ) as web:
        assert web.post(RESET, json=SEED).is_success
        with ThreadPoolExecutor(2) as workers:
            futures = [
                workers.submit(web.post, DEBUG, json={**REQUEST, "session_id": key})
                for key in ("a", "b")
            ]
            for future in futures:
                response = ChatResponse.model_validate(future.result().json())
                assert response.trace and response.trace.turn_index == 1


def test_recover_committed_write_after_lost_checkpoint_ack(
    config: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys: list[str] = []
    replayed: list[bool] = []
    settle = nodes._settle

    def lose_ack(visit: Visit, result: ToolResult, card: ConfirmationSnapshot) -> None:
        receipt = MutationResult.model_validate(result.facts)
        keys.append(receipt.idempotency_key)
        replayed.append(receipt.replayed)
        if not receipt.replayed:
            raise RuntimeError("simulated process exit before checkpoint")
        settle(visit, result, card)

    monkeypatch.setattr(nodes, "_settle", lose_ack)
    with TestClient(
        create_app(config, case_model(script(), 2)), raise_server_exceptions=False
    ) as web:
        assert web.post(RESET, json=SEED).is_success
        assert web.post(CHAT, json=REQUEST).is_success
        assert web.post(CHAT, json=CONFIRM).status_code == 500
    with TestClient(
        create_app(config, ScriptedFakeChatModel(), clock=lambda: ANCHOR + timedelta(hours=1))
    ) as web:
        state = ChatResponse.model_validate(
            web.post(DEBUG, json={**REQUEST, "message": "进度？"}).json()
        )
        assert state.fsm_state == "SETTLED" and state.trace and state.trace.turn_index == 2
        rows = web.get("/api/debug/orders/recent-delivery").json()["after_sales"]
        assert len(rows) == 1 and rows[0]["after_sales_id"] == state.entity_id
    assert len(keys) == 2 and keys[0] == keys[1] and replayed == [False, True]


def test_interrupted_first_turn_resumes_for_original_buyer_only(config: Settings) -> None:
    with TestClient(create_app(config, case_model([]))) as web:
        assert web.post(RESET, json=SEED).is_success
        assert web.post(CHAT, json=REQUEST).status_code == 503
    with TestClient(
        create_app(
            config,
            case_model([ScriptedStep(structured={}), ScriptedStep(structured={})]),
        )
    ) as web:
        assert web.post(CHAT, json={**REQUEST, "user_id": "member"}).status_code == 404
        resumed = web.post(DEBUG, json=REQUEST)
        assert resumed.is_success, resumed.text
        assert resumed.json()["trace"]["turn_index"] == 1
        assert web.post(DEBUG, json=REQUEST).json()["trace"]["turn_index"] == 2


@pytest.mark.parametrize("interrupted", ["read", "write_proposal", "expired_write"])
def test_retry_after_model_outage(config: Settings, interrupted: str) -> None:
    steps = script()
    split = 1 if interrupted == "read" else 4
    with TestClient(create_app(config, case_model(steps[:split], 2))) as web:
        assert web.post(RESET, json=SEED).is_success
        if interrupted != "read":
            assert web.post(CHAT, json=REQUEST).json()["fsm_state"] == "AWAITING_USER_CONFIRM"
        failed = web.post(CHAT, json=REQUEST if interrupted == "read" else CONFIRM)
        assert failed.status_code == 503
        assert web.get("/api/debug/orders/recent-delivery").json()["after_sales"] == []
    remaining = steps[split:]
    now = ANCHOR
    if interrupted == "expired_write":
        now += timedelta(hours=1)
        remaining += steps[2:]
    with TestClient(create_app(config, case_model(remaining), clock=lambda: now)) as web:
        recovered = web.post(DEBUG, json=CONFIRM).json()
        if interrupted != "write_proposal":
            assert recovered["fsm_state"] == "AWAITING_USER_CONFIRM"
            assert "退货运费" in recovered["reply"]
            assert recovered["trace"]["turn_index"] == (1 if interrupted == "read" else 2)
            assert web.get("/api/debug/orders/recent-delivery").json()["after_sales"] == []
            recovered = web.post(DEBUG, json=CONFIRM).json()
        assert recovered["fsm_state"] == "SETTLED"
        assert len(web.get("/api/debug/orders/recent-delivery").json()["after_sales"]) == 1


def test_cli_admission_retry_and_interrupt(
    config: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SHOPPILOT_DB_URL", config.db_url)
    monkeypatch.setenv("SHOPPILOT_CHECKPOINT_DB_PATH", str(config.checkpoint_db_path))
    monkeypatch.setenv("SHOPPILOT_ENV", "test")
    monkeypatch.setenv("SHOPPILOT_LLM_PROVIDER", "fake")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    inputs = iter(["申请退货"])

    def prompt(_: str) -> str:
        try:
            return next(inputs)
        except StopIteration:
            raise KeyboardInterrupt from None

    monkeypatch.setattr("builtins.input", prompt)
    assert main(["chat", "--user", "missing", "--scenario", "demo_base.yaml"]) == 1
    rejected = capsys.readouterr()
    assert "NOT_FOUND" in rejected.err and "会话 " not in rejected.out
    assert main(["chat", "--user", "buyer", "--session", "retry"]) == 0
    output = capsys.readouterr()
    assert "会话 retry" in output.out and "重试" in output.err
