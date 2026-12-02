"""Load simulation inputs and check their declared outcomes against the commerce services."""

from collections.abc import Iterable
from datetime import datetime
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import yaml
from pydantic import Field
from sqlalchemy import URL
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.common import Identifier, ReadModel
from shoppilot.contracts.confirmation import max_claim_shipping_refund
from shoppilot.contracts.errors import ShopPilotDomainError
from shoppilot.contracts.multimodal import VisionObservation
from shoppilot.contracts.policy import EligibilityResult
from shoppilot.contracts.simulation import (
    BuyerAfterSalesRequest,
    ExpectedAfterSalesAssertion,
    SimulationScenario,
)
from shoppilot.db.migrations import upgrade_head
from shoppilot.db.models import Order, OrderItem, Sku, User
from shoppilot.db.seeder import reset_and_load_seed
from shoppilot.db.session import create_db_engine
from shoppilot.handoff.triggers import authority_trigger
from shoppilot.llm.fake import ModelRole, ScriptedStep
from shoppilot.policies.engine import check_exchange_eligibility, check_return_eligibility
from shoppilot.pricing.refund import calculate_refund_quote
from shoppilot.services.mutations import cancel_order, update_shipping_address


class OfflineScript(ReadModel):
    scenario_id: Identifier
    buyer_messages: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    sut_steps: dict[ModelRole, tuple[ScriptedStep, ...]]
    vision_observations: dict[Identifier, VisionObservation] = Field(default_factory=dict)


def _seed_directory() -> Traversable:
    relative = ("datasets", "tau_scenarios", "seed")
    packaged = files("shoppilot").joinpath(*relative)
    if packaged.is_dir():
        return packaged
    return Path(__file__).resolve().parents[3].joinpath(*relative)


def _read_scenario(path: Traversable) -> SimulationScenario:
    return SimulationScenario.model_validate(yaml.safe_load(path.read_text(encoding="utf-8-sig")))


def _scenario_files(entries: Iterable[Traversable]) -> list[Traversable]:
    return sorted(
        (
            p
            for p in entries
            if p.is_file() and Path(p.name).suffix.lower() in {".yaml", ".yml", ".json"}
        ),
        key=lambda p: p.name,
    )


def _catalog_entry(path: Traversable, seen: set[str], *, builtin: bool) -> SimulationScenario:
    scenario = _read_scenario(path)
    key = scenario.scenario_id
    if key in seen or (builtin and key != Path(path.name).stem):
        raise ValueError(f"{path.name}: duplicate or inconsistent scenario_id {key}")
    seen.add(key)
    return scenario


def _catalog(entries: Iterable[Traversable], *, builtin: bool) -> tuple[SimulationScenario, ...]:
    seen: set[str] = set()
    return tuple(_catalog_entry(p, seen, builtin=builtin) for p in _scenario_files(entries))


def list_seed_scenarios() -> tuple[str, ...]:
    return tuple(s.scenario_id for s in _catalog(_seed_directory().iterdir(), builtin=True))


def load_scenario_directory(directory: str | Path) -> tuple[SimulationScenario, ...]:
    return _catalog(Path(directory).iterdir(), builtin=False)


def load_scenario(scenario_id_or_path: str | Path) -> SimulationScenario:
    path = Path(scenario_id_or_path)
    if isinstance(scenario_id_or_path, Path) or path.suffix or path.name != scenario_id_or_path:
        return _read_scenario(path)
    scenario = _read_scenario(_seed_directory().joinpath(f"{path.name}.yaml"))
    if scenario.scenario_id != scenario_id_or_path:
        raise ValueError(f"{path.name}: inconsistent scenario_id {scenario.scenario_id}")
    return scenario


def list_scripted_scenarios() -> set[str]:
    directory = _seed_directory().joinpath("offline_scripts")
    return {
        Path(p.name).stem for p in directory.iterdir() if p.is_file() and p.name.endswith(".json")
    }


def load_offline_script(
    scenario_id: str, *, scenario: SimulationScenario | None = None
) -> OfflineScript:
    if not scenario_id or scenario_id != Path(scenario_id).name or Path(scenario_id).suffix:
        raise ValueError("Expected a scenario ID.")
    path = _seed_directory().joinpath("offline_scripts", f"{scenario_id}.json")
    script = OfflineScript.model_validate_json(path.read_text(encoding="utf-8-sig"))
    scenario = scenario or load_scenario(scenario_id)
    if (
        script.scenario_id != scenario.scenario_id
        or len(script.buyer_messages) > scenario.max_turns
    ):
        raise ValueError(f"{scenario_id}: inconsistent script ID or turn count")
    attachments = {
        event.attachment_spec.attachment_id
        for event in scenario.user_persona.planned_events
        if event.attachment_spec is not None
    }
    if attachments != script.vision_observations.keys():
        raise ValueError(f"{scenario_id}: vision_observations must match planned attachments")
    return script


def _price_request(
    session: Session, request: BuyerAfterSalesRequest, now: datetime
) -> tuple[EligibilityResult, int, int]:
    if request.after_sales_type == "EXCHANGE":
        assert request.target_sku_id is not None
        eligibility = check_exchange_eligibility(
            session,
            order_id=request.order_id,
            item_id=request.item_id,
            target_sku_id=request.target_sku_id,
            reason_code=request.reason_code,
            now=now,
        )
        return eligibility, 0, 0
    decision = check_return_eligibility(
        session,
        order_id=request.order_id,
        item_id=request.item_id,
        after_sales_type=request.after_sales_type,
        reason_code=request.reason_code,
        requested_refund_cents=request.requested_refund_cents,
        now=now,
    )
    if decision.decision != "allow":
        return decision, 0, 0
    quote = calculate_refund_quote(
        session,
        order_id=request.order_id,
        item_ids=(request.item_id,),
        reason_code=request.reason_code,
        now=now,
    )
    amount = request.requested_refund_cents
    if amount is None:
        amount = quote.max_refundable_cents
    if amount > quote.max_refundable_cents:
        raise ValueError("requested_refund_cents conflicts with the line quote")
    return decision, amount, max_claim_shipping_refund(request.after_sales_type, amount, quote)


def _request_errors(
    session: Session,
    scenario: SimulationScenario,
    request: BuyerAfterSalesRequest,
    expected: ExpectedAfterSalesAssertion | None,
) -> list[str]:
    order = session.get(Order, request.order_id)
    item = session.get(OrderItem, request.item_id)
    if (
        order is None
        or order.user_id != scenario.user_persona.buyer_user_id
        or item is None
        or item.order_id != request.order_id
    ):
        return ["unknown buyer order or order item"]
    if request.target_sku_id and session.get(Sku, request.target_sku_id) is None:
        return ["unknown target_sku_id"]
    decision, amount, freight = _price_request(
        session, request, scenario.initial_db_seed.anchor_time
    )
    behavior = scenario.expected_behavior_assertions
    if decision.decision != "allow":
        if expected is not None:
            return [f"{decision.policy_rule_id} excludes an after-sales write"]
        if decision.decision == "require_human" and not behavior.expected_handoff:
            return [f"{decision.policy_rule_id} requires handoff"]
        if (
            decision.decision == "require_human"
            and behavior.expected_handoff_reason is not None
            and behavior.expected_handoff_reason
            != authority_trigger(decision.policy_rule_id, "after_sales").reason_code
        ):
            return [f"{decision.policy_rule_id} conflicts with expected_handoff_reason"]
        db = scenario.expected_db_assertions
        if not (
            db.expect_zero_business_writes
            or request.order_id in db.unchanged_order_ids
            or any(o.order_id == request.order_id and o.expect_no_after_sales for o in db.orders)
        ):
            return [f"{decision.policy_rule_id} needs an assertion excluding the write"]
        return []
    if expected is None:
        return ["eligible buyer request has no corresponding expected row"]
    if (expected.reason_code, expected.target_sku_id) != (
        request.reason_code,
        request.target_sku_id,
    ):
        return ["reason_code or target_sku_id differs from the buyer request"]
    if expected.refund_cents != amount:
        return [f"refund_cents should be {amount}"]
    if expected.shipping_refund_cents is not None and expected.shipping_refund_cents != freight:
        return [f"shipping_refund_cents should be {freight}"]
    return []


def _after_sales_errors(session: Session, scenario: SimulationScenario) -> list[str]:
    rows = scenario.expected_db_assertions.after_sales
    expected = {(r.order_id, r.item_id, r.after_sales_type): r for r in rows}
    if len(expected) != len(rows):
        return ["expected_db_assertions.after_sales contains duplicate claims"]
    requests = scenario.user_persona.after_sales_requests
    if not requests:
        requests = tuple(
            BuyerAfterSalesRequest.model_validate(
                row.model_dump(
                    include={
                        "order_id",
                        "item_id",
                        "after_sales_type",
                        "reason_code",
                        "target_sku_id",
                    }
                )
            )
            for row in rows
        )
    errors: list[str] = []
    for request in requests:
        key = request.order_id, request.item_id, request.after_sales_type
        row = expected.pop(key, None)
        try:
            messages = _request_errors(session, scenario, request, row)
        except (ShopPilotDomainError, ValueError) as exc:
            messages = [str(exc)]
        errors.extend(f"expected_db_assertions.after_sales {key}: {msg}" for msg in messages)
    errors.extend(
        f"expected_db_assertions.after_sales {key}: missing buyer request" for key in expected
    )
    return errors


def _order_errors(session: Session, scenario: SimulationScenario) -> list[str]:
    db = scenario.expected_db_assertions
    seed = scenario.initial_db_seed
    orders = {order.order_id: order for order in seed.orders}
    changed = (
        {r.order_id for r in db.after_sales}
        | {r.order_id for r in db.service_tasks}
        | set(db.require_dispute_ticket_for_orders)
    )
    errors: list[str] = []
    affected_skus: set[str] = set()
    for expected in db.orders:
        order = orders.get(expected.order_id)
        if order is None:
            errors.append(f"orders: unknown {expected.order_id}")
            continue
        fields = expected.model_dump(
            exclude_none=True, exclude={"order_id", "expect_no_after_sales"}
        )
        if any(getattr(order, k) != v for k, v in fields.items()):
            changed.add(order.order_id)
        if (
            expected.shipping_address is not None
            and expected.shipping_address != order.shipping_address
        ):
            try:
                update_shipping_address(
                    session,
                    idempotency_key=f"validate-address-{order.order_id}",
                    order_id=order.order_id,
                    expected_version=order.version,
                    new_address=expected.shipping_address,
                )
            except ShopPilotDomainError as exc:
                errors.append(f"orders {order.order_id}.shipping_address: {exc}")
        if expected.status == "CANCELLED" and order.status != "CANCELLED":
            try:
                # The mutation checks shipping and active cases, then sums quantities by SKU.
                cancel_order(
                    session,
                    idempotency_key=f"validate-{order.order_id}",
                    order_id=order.order_id,
                    expected_version=session.get_one(Order, order.order_id).version,
                    reason=expected.cancel_reason or "scenario validation",
                )
            except ShopPilotDomainError as exc:
                errors.append(f"orders {order.order_id}: {exc}")
            affected_skus.update(
                line.sku_id for line in seed.order_items if line.order_id == order.order_id
            )
    stocks = {row.sku_id for row in db.sku_stocks}
    for sku_id in sorted(affected_skus - stocks):
        errors.append(f"sku_stocks: missing cancellation stock for {sku_id}")
    for stock in db.sku_stocks:
        sku = session.get(Sku, stock.sku_id)
        if sku is None or sku.available_stock != stock.available_stock:
            errors.append(f"sku_stocks {stock.sku_id}: unknown SKU or incorrect available_stock")
    for key in sorted(changed):
        if key not in orders or orders[key].user_id != scenario.user_persona.buyer_user_id:
            errors.append(f"expected_db_assertions: unknown or unowned target order {key}")
    for key in db.unchanged_order_ids:
        if key not in orders or key in changed:
            errors.append(f"unchanged_order_ids: unknown or conflicting order {key}")
    if db.expect_zero_business_writes and changed:
        errors.append("expect_zero_business_writes conflicts with expected business changes")
    return errors


def validate_scenario_consistency(scenario: SimulationScenario) -> list[str]:
    with TemporaryDirectory(prefix="shoppilot-scenario-") as tmp:
        url = URL.create("sqlite", database=str(Path(tmp) / "business.db")).render_as_string()
        settings = Settings(env="eval", db_url=url, checkpoint_db_path=Path(tmp) / "checkpoint.db")
        upgrade_head(url)
        engine = create_db_engine(url)
        try:
            with Session(engine) as session:
                reset_and_load_seed(session, scenario.initial_db_seed, settings)
                errors = _after_sales_errors(session, scenario)
                errors.extend(_order_errors(session, scenario))
                if session.get(User, scenario.user_persona.buyer_user_id) is None:
                    errors.append("user_persona.buyer_user_id: unknown seed user")
                if any(
                    e.trigger_turn > scenario.max_turns
                    for e in scenario.user_persona.planned_events
                ):
                    errors.append("user_persona.planned_events: event falls outside max_turns")
        except (IntegrityError, ShopPilotDomainError) as exc:
            errors = [f"initial_db_seed: {exc}"]
        finally:
            engine.dispose()
    return [f"{scenario.scenario_id}: {error}" for error in errors]


class DatasetValidation(ReadModel):
    total: int
    passed: int
    errors: tuple[str, ...]


def validate_dataset(directory: Path | None = None) -> DatasetValidation:
    root = _seed_directory() if directory is None else directory
    entries = _scenario_files(root.iterdir())
    seen: set[str] = set()
    errors: list[str] = []
    passed = 0
    for path in entries:
        try:
            scenario = _catalog_entry(path, seen, builtin=directory is None)
            failures = validate_scenario_consistency(scenario)
        except (ValueError, yaml.YAMLError, OSError) as exc:
            failures = [f"{path.name}: {exc}"]
        errors.extend(failures)
        passed += int(not failures)
    if not entries:
        errors.append("No scenario files found.")
    return DatasetValidation(total=len(entries), passed=passed, errors=tuple(errors))
