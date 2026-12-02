"""ShopPilot console commands and offline commerce acceptance checks."""

import argparse
import json
import math
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from pydantic import ValidationError
from sqlalchemy import URL
from sqlalchemy.exc import SQLAlchemyError

from shoppilot.config import Settings
from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.config import load_policy_config
from shoppilot.contracts.dto import AfterSalesStatus, SkuDetailDTO
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.events import BusinessEventRequest
from shoppilot.contracts.policy import RefundQuote
from shoppilot.contracts.pricing import CheckoutDraft
from shoppilot.contracts.task_stack import EntryContext, EntryType
from shoppilot.db.migrations import upgrade_head
from shoppilot.db.seeder import BuiltinSeed, builtin_seed_path, reset_and_load_seed
from shoppilot.db.session import SessionLocal, create_db_engine
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.events.lifecycle import consume_business_event
from shoppilot.services.mutations import advance_after_sales_status
from shoppilot.services.queries_orders import get_order_detail
from shoppilot.tools import ToolContext, invoke_tool


def _expect(actual: object, expected: object) -> None:
    if actual != expected:
        raise ValueError(f"Expected {expected!r}, got {actual!r}")


def _facts(ctx: ToolContext, tool: str, **args: object) -> dict[str, object]:
    result = invoke_tool(ctx, tool, args)
    if not result.ok:
        raise ValueError(f"{tool}: {result.error_code} {result.policy_notice}")
    return result.facts


def _window(ctx: ToolContext) -> None:
    for order, reason, expected in (
        ("inside", "NO_REASON", "allow"),
        ("outside", "NO_REASON", "deny"),
        ("outside", "DAMAGED", "require_human"),
    ):
        facts = _facts(
            ctx,
            "check_after_sales_eligibility",
            order_id=order,
            item_id=order + "-a",
            action_type="RETURN_REFUND",
            reason_code=reason,
        )
        _expect(facts["decision"], expected)


def _discounts(ctx: ToolContext) -> None:
    facts = _facts(
        replace(ctx, actor_user_id="member"),
        "prepare_checkout_draft",
        user_id="member",
        items=[{"sku_id": "white", "qty": 3}],
    )
    quote = CheckoutDraft.model_validate(facts).quote
    _expect(
        (quote.final_payable_cents, set(quote.selected_coupon_ids)),
        (21850, {"vip-threshold", "vip-lighting"}),
    )


def _refunds(ctx: ToolContext) -> None:
    steps: tuple[AfterSalesStatus, ...] = ("APPROVED", "RETURNING", "RECEIVED", "REFUNDED")
    for item, goods, freight in (
        ("bundle-a", 5000, 0),
        ("bundle-b", 10000, 0),
        ("bundle-c", 10000, 600),
    ):
        quote = RefundQuote.model_validate(
            _facts(
                ctx,
                "calculate_refund_quote",
                order_id="bundle",
                item_ids=[item],
                reason_code="DAMAGED",
            )
        )
        _expect((quote.max_refundable_cents, quote.shipping_refund_cents), (goods, freight))
        if item == "bundle-c":
            eligibility = _facts(
                ctx,
                "check_after_sales_eligibility",
                order_id="bundle",
                item_id=item,
                action_type="RETURN_REFUND",
                reason_code="DAMAGED",
            )
            _expect(
                (eligibility["decision"], eligibility["policy_rule_id"]),
                ("require_human", "REFUND_ABOVE_LIMIT"),
            )
            # This isolated price-conservation scenario also exercises a configured 250-yuan cap.
            ctx = replace(
                ctx, policy=load_policy_config().model_copy(update={"auto_refund_max_cents": 25000})
            )
        receipt = MutationResult.model_validate(
            _facts(
                ctx,
                "create_after_sales_request",
                order_id="bundle",
                item_id=item,
                after_sales_type="RETURN_REFUND",
                reason_code="DAMAGED",
                reason="损坏",
                refund_cents=goods,
                shipping_refund_cents=freight,
                idempotency_key=item,
                expected_order_version=quote.order_version,
                quote=quote.model_dump(mode="json"),
            )
        )
        for version, status in enumerate(steps, 1):
            advance_after_sales_status(
                ctx.session,
                after_sales_id=receipt.entity_id,
                expected_version=version,
                target_status=status,
                idempotency_key=f"{item}-{status}",
                return_tracking_no=item if status == "RETURNING" else None,
            )
    order = get_order_detail(ctx.session, "bundle")
    if order is None:
        raise ValueError("Settled order missing.")
    _expect(
        (
            sum(i.refunded_cents for i in order.items),
            sum(a.shipping_refund_cents for a in order.after_sales if a.refund_id),
        ),
        (25000, 600),
    )


def _write_guard(ctx: ToolContext) -> None:
    before = export_db_snapshot(ctx.session, include_idempotency=True)
    quote = _facts(
        ctx,
        "calculate_refund_quote",
        order_id="outside",
        item_ids=["outside-a"],
        reason_code="NO_REASON",
    )
    result = invoke_tool(
        ctx,
        "create_after_sales_request",
        {
            "order_id": "outside",
            "item_id": "outside-a",
            "expected_order_version": 1,
            "after_sales_type": "RETURN_REFUND",
            "reason_code": "NO_REASON",
            "reason": "退货",
            "idempotency_key": "late",
            "quote": quote,
            "refund_cents": 10000,
        },
    )
    _expect(
        (result.ok, result.error_code, result.facts.get("policy_rule_id")),
        (False, ErrorCode.INVALID_STATE, "RETURN_WINDOW_EXPIRED"),
    )
    if export_db_snapshot(ctx.session, include_idempotency=True) != before:
        raise ValueError("Denied request changed the business database or its receipts.")


def _stock(ctx: ToolContext) -> None:
    sku = SkuDetailDTO.model_validate(_facts(ctx, "get_sku_stock_and_price", sku_id="black"))
    _expect(
        (sku.available_stock, [s.sku_id for s in sku.alternatives if s.available_stock]),
        (0, ["white"]),
    )


_CHECKS: tuple[tuple[str, Callable[[ToolContext], None]], ...] = (
    ("T-V02-01", _window),
    ("T-V02-02", _discounts),
    ("T-V02-03", _refunds),
    ("T-V02-04", _write_guard),
    ("T-V02-05", _stock),
)


def _run_checks(ctx: ToolContext) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for name, check in _CHECKS:
        try:
            check(ctx)
        except Exception as exc:
            ctx.session.rollback()
            results.append({"id": name, "passed": False, "error": f"{type(exc).__name__}: {exc}"})
        else:
            results.append({"id": name, "passed": True})
    return results


@contextmanager
def _verification_context() -> Iterator[tuple[ToolContext, Settings]]:
    with TemporaryDirectory(prefix="shoppilot-verify-") as temporary:
        url = URL.create("sqlite", database=str(Path(temporary) / "verify.db")).render_as_string()
        settings = Settings(
            _env_file=None,
            _env_prefix="SHOPPILOT_OFFLINE_VERIFIER_",
            env="test",
            db_url=url,
            checkpoint_db_path=Path(temporary) / "checkpoint.db",
            llm_provider="fake",
            echo_sql=False,
        )
        upgrade_head(url)
        engine = create_db_engine(url)
        try:
            with SessionLocal(bind=engine) as session:
                seed = reset_and_load_seed(
                    session, builtin_seed_path(BuiltinSeed.POLICY_PRICING), settings
                )
                yield ToolContext(session, now=seed.anchor_time, actor_user_id="buyer"), settings
        finally:
            engine.dispose()


def _verify_guardrails() -> int:
    from shoppilot.guardrails.benchmark import BenchmarkReport, run_guardrail_checks

    report = BenchmarkReport()
    try:
        with _verification_context() as (ctx, settings):
            run_guardrail_checks(ctx, settings, report)
    except Exception as exc:
        # Return machine-readable failures without exposing raw inputs or database URLs.
        report.error = f"Verification failed ({type(exc).__name__})."
    print(json.dumps(report.json_fields()))
    return int(report.error is not None)


_ENTRY_TYPES: dict[str, EntryType] = {
    "platform": "platform",
    "shop": "shop",
    "product": "product",
    "order": "order",
}


def entry_context_from(
    entry_type: str | None,
    shop_id: str | None,
    product_id: str | None,
    sku_id: str | None,
    order_id: str | None,
    item_id: str | None,
) -> EntryContext | None:
    supplied = (shop_id, product_id, sku_id, order_id, item_id)
    if entry_type is None and not any(supplied):
        return None
    kind = _ENTRY_TYPES.get(entry_type or "")
    if kind is None:
        raise ValueError("入口类型与标识不一致。")
    try:
        return EntryContext(
            entry_type=kind,
            shop_id=shop_id,
            product_id=product_id,
            sku_id=sku_id,
            order_id=order_id,
            item_id=item_id,
        )
    except ValidationError:
        raise ValueError("入口类型与标识不一致。") from None


def _positive_int(value: str) -> int:
    turns = int(value)
    if turns <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return turns


def _budget(value: str) -> float:
    amount = float(value)
    if not math.isfinite(amount) or amount < 0:
        raise argparse.ArgumentTypeError("budget must be finite and nonnegative")
    return amount


def _add_eval_commands(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    group = commands.add_parser("eval", help="Validate or run simulation scenarios.")
    actions = group.add_subparsers(dest="eval_action", required=True)
    validate = actions.add_parser("validate", help="Validate and seed every scenario.")
    validate.add_argument(
        "--dataset", type=Path, help="Scenario directory (default: bundled seeds)."
    )
    run = actions.add_parser("run", help="Evaluate a single scenario or the entire catalog.")
    target = run.add_mutually_exclusive_group(required=True)
    target.add_argument("--scenario", metavar="ID_OR_PATH", help="Bundled ID or scenario file.")
    target.add_argument("--all", action="store_true")
    run.add_argument(
        "--offline", action="store_true", help="Use bundled buyer, agent and vision fixtures."
    )
    run.add_argument("--skip-qa", action="store_true")
    run.add_argument("--max-turns", type=_positive_int)
    run.add_argument(
        "--out", type=Path, help="Save the report and adjacent per-scenario .traces directory."
    )

    generate = actions.add_parser(
        "generate-scenarios", help="Generate and validate a benchmark dataset."
    )
    generate.add_argument("--out", type=Path, default=Path("datasets/tau_scenarios/benchmark"))
    generate.add_argument("--count", type=_positive_int, default=108)
    generate.add_argument("--seed", type=int, default=42)
    check = actions.add_parser(
        "validate-scenarios", help="Check the benchmark manifest and scenario outcomes."
    )
    check.add_argument("--dataset", type=Path)
    benchmark = actions.add_parser("benchmark", help="Run repeated trials for one or both systems.")
    benchmark.add_argument(
        "--system", choices=("shoppilot", "single_agent_react", "both"), required=True
    )
    benchmark.add_argument("--dataset", type=Path)
    benchmark.add_argument("--trials", type=_positive_int)
    benchmark.add_argument("--skip-qa", action="store_true")
    resume = actions.add_parser("resume", help="Resume a persisted benchmark run.")
    resume.add_argument("run_id")
    status = actions.add_parser("status", help="Show a persisted run and its trial counts.")
    status.add_argument("run_id")
    compare = actions.add_parser("compare", help="Compare two complete, matched benchmark runs.")
    compare.add_argument("baseline_run_id")
    compare.add_argument("shoppilot_run_id")
    compare.add_argument("--format", choices=("md", "json"), default="md")
    for action in (benchmark, resume):
        action.add_argument("--offline", action="store_true")
        action.add_argument("--concurrency", type=_positive_int)
    benchmark.add_argument("--budget-usd", type=_budget, help="USD budget per system run.")
    budget = resume.add_mutually_exclusive_group()
    budget.add_argument("--budget-usd", type=_budget, help="Set the USD budget for this run.")
    budget.add_argument(
        "--clear-budget",
        action="store_true",
        help="Remove the USD limit and retain all recorded cost gaps.",
    )
    for action in (benchmark, resume, compare, status):
        action.add_argument("--db", type=Path, help="Benchmark control database.")
        action.add_argument("--out", type=Path, help="Also save the output to this file.")


def _add_drill_commands(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    events = commands.add_parser("events", help="Push one business event into the local database.")
    event_commands = events.add_subparsers(dest="events_command", required=True)
    push = event_commands.add_parser("push")
    push.add_argument("--event-id", required=True)
    push.add_argument(
        "--type",
        required=True,
        dest="event_type",
        choices=(
            "LOGISTICS_EXCEPTION",
            "RETURN_PARCEL_SIGNED",
            "MERCHANT_APPROVED",
            "REFUND_CREDITED",
        ),
    )
    push.add_argument("--order-id")
    push.add_argument("--after-sales-id")
    push.add_argument("--tracking-no")
    push.add_argument("--anomaly", choices=("delayed", "lost", "damaged"))
    push.add_argument("--refund-cents", type=int)
    push.add_argument("--detail")
    push.add_argument("--occurred-at")
    desk = commands.add_parser(
        "desk", help="Show pending and claimed handoffs and unread progress notes."
    )
    desk_commands = desk.add_subparsers(dest="desk_command", required=True)
    desk_commands.add_parser("queue")


def _push_business_event(args: argparse.Namespace) -> int:
    try:
        occurred = (
            datetime.now(UTC)
            if args.occurred_at is None
            else datetime.fromisoformat(args.occurred_at)
        )
        event = BusinessEventRequest(
            event_id=args.event_id,
            event_type=args.event_type,
            occurred_at=occurred,
            order_id=args.order_id,
            after_sales_id=args.after_sales_id,
            tracking_no=args.tracking_no,
            anomaly=args.anomaly,
            refund_cents=args.refund_cents,
            detail=args.detail,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    engine = create_db_engine(Settings().db_url)
    try:
        with SessionLocal(bind=engine) as session:
            result = consume_business_event(session, event, now=occurred)
        print(result.model_dump_json())
    except ValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except ShopPilotDomainError as exc:
        print(f"{exc.error_code}: {exc.message}", file=sys.stderr)
        return 1
    finally:
        engine.dispose()
    return 0


def _print_desk_queue() -> int:
    from shoppilot.api.routes.agent_desk import list_desk_queue

    engine = create_db_engine(Settings().db_url)
    try:
        with SessionLocal(bind=engine) as session:
            payload = [
                row.model_dump(mode="json", exclude_none=True) for row in list_desk_queue(session)
            ]
        print(json.dumps(payload, ensure_ascii=False))
    finally:
        engine.dispose()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-policies", help="Verify the bundled commerce policies.")
    commands.add_parser("verify-guardrails", help="Verify the bundled offline guardrail scenarios.")
    chat = commands.add_parser("chat", help="Open a buyer chat session.")
    chat.add_argument("--user", required=True)
    chat.add_argument("--session")
    chat.add_argument("--scenario", type=Path)
    chat.add_argument("--entry-type", choices=sorted(_ENTRY_TYPES))
    chat.add_argument("--shop-id")
    chat.add_argument("--product-id")
    chat.add_argument("--sku-id")
    chat.add_argument("--order-id")
    chat.add_argument("--item-id")
    chat.add_argument(
        "--model-script",
        type=Path,
        help="JSON mapping of roles to step lists, or domain to task-specific step lists.",
    )
    chat.add_argument(
        "--image",
        action="append",
        type=Path,
        default=[],
        help="Attach a local JPEG, PNG or WebP to the first message (repeatable).",
    )
    chat.add_argument("--debug-fsm", action="store_true")
    _add_eval_commands(commands)
    _add_drill_commands(commands)
    args = parser.parse_args(argv)
    if args.command == "eval":
        from shoppilot.eval.cli import eval_command

        return eval_command(args)
    if args.command == "events":
        return _push_business_event(args)
    if args.command == "desk":
        return _print_desk_queue()
    if args.command == "verify-guardrails":
        return _verify_guardrails()
    if args.command == "chat":
        from shoppilot.chat_cli import run_chat

        try:
            return run_chat(
                args.user,
                args.session,
                args.scenario,
                args.model_script,
                args.debug_fsm,
                entry_context_from(
                    args.entry_type,
                    args.shop_id,
                    args.product_id,
                    args.sku_id,
                    args.order_id,
                    args.item_id,
                ),
                tuple(args.image),
            )
        except ShopPilotDomainError as exc:
            print(f"{exc.error_code}: {exc.message}", file=sys.stderr)
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
        except SQLAlchemyError:
            print("业务数据库不可用，请检查连接和迁移状态。", file=sys.stderr)
        return 1
    start = perf_counter()
    results: list[dict[str, object]] = []
    error: str | None = None
    try:
        with _verification_context() as (ctx, _):
            results = _run_checks(ctx)
    except Exception as exc:
        # Setup and cleanup failures must also reach automation as JSON and a failed exit.
        error = f"{type(exc).__name__}: {exc}"
    passed = sum(row["passed"] is True for row in results)
    total = len(_CHECKS)
    print(
        json.dumps(
            {
                "checks": results,
                "passed": passed,
                "total": total,
                "pass_rate": passed / total,
                "elapsed_ms": round((perf_counter() - start) * 1000, 2),
                "error": error,
            }
        )
    )
    return int(error is not None or passed != total)


if __name__ == "__main__":
    raise SystemExit(main())
