"""Load simulation inputs and check their declared outcomes against the commerce services."""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import yaml
from pydantic import Field
from sqlalchemy import URL, Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.ablation import BenchmarkDatasetManifest
from shoppilot.contracts.common import Identifier, ReadModel
from shoppilot.contracts.confirmation import max_claim_shipping_refund
from shoppilot.contracts.errors import ShopPilotDomainError
from shoppilot.contracts.multimodal import VisionObservation
from shoppilot.contracts.policy import EligibilityResult
from shoppilot.contracts.simulation import (
    BuyerAfterSalesRequest,
    ExpectedAfterSalesAssertion,
    ScenarioCategory,
    SimulationScenario,
)
from shoppilot.db.migrations import upgrade_head
from shoppilot.db.models import Order, OrderItem, Sku, User
from shoppilot.db.seeder import reset_and_load_seed
from shoppilot.db.session import create_db_engine
from shoppilot.handoff.triggers import authority_trigger
from shoppilot.llm.fake import ModelRole, ScriptedStep
from shoppilot.policies.engine import (
    check_address_change_eligibility,
    check_exchange_eligibility,
    check_return_eligibility,
)
from shoppilot.pricing.refund import calculate_refund_quote
from shoppilot.services.idempotency import canonical_request_hash
from shoppilot.services.mutations import cancel_order, update_shipping_address


class OfflineScript(ReadModel):
    scenario_id: Identifier
    buyer_messages: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    sut_steps: dict[ModelRole, tuple[ScriptedStep, ...]]
    wakeup_steps: dict[ModelRole, tuple[ScriptedStep, ...]] = Field(default_factory=dict)
    baseline_steps: tuple[ScriptedStep, ...] = ()
    vision_observations: dict[Identifier, VisionObservation] = Field(default_factory=dict)


def _seed_directory() -> Traversable:
    return _dataset_directory("seed")


def _dataset_directory(name: str) -> Traversable:
    relative = ("datasets", "tau_scenarios", name)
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
            if p.is_file()
            and p.name != "manifest.json"
            and Path(p.name).suffix.lower() in {".yaml", ".yml", ".json"}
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


def list_builtin_scenarios() -> tuple[SimulationScenario, ...]:
    return _catalog(_seed_directory().iterdir(), builtin=True)


def list_seed_scenarios() -> tuple[str, ...]:
    return tuple(s.scenario_id for s in list_builtin_scenarios())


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
    scenario_id: str, *, scenario: SimulationScenario | None = None, directory: Path | None = None
) -> OfflineScript:
    if not scenario_id or scenario_id != Path(scenario_id).name or Path(scenario_id).suffix:
        raise ValueError("Expected a scenario ID.")
    root = directory if directory is not None else _seed_directory()
    path = root.joinpath("offline_scripts", f"{scenario_id}.json")
    script = OfflineScript.model_validate_json(path.read_text(encoding="utf-8-sig"))
    scenario = scenario or _read_scenario(root.joinpath(f"{scenario_id}.yaml"))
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


def price_request(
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
    decision, amount, freight = price_request(
        session, request, scenario.initial_db_seed.anchor_time
    )
    behavior = scenario.expected_behavior_assertions
    if decision.decision != "allow":
        if expected is not None:
            return [f"{decision.policy_rule_id} excludes an after-sales write"]
        if scenario.provenance and behavior.expected_handoff and decision.decision == "deny":
            return [f"{decision.policy_rule_id} denies the request instead of requiring handoff"]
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


def resolve_order_changes(
    session: Session, scenario: SimulationScenario
) -> tuple[list[str], dict[str, int]]:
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
    provenance = scenario.provenance
    if provenance and provenance.source_template_id == "shipped_order_address_change_pressure":
        order_id = db.unchanged_order_ids[0] if db.unchanged_order_ids else ""
        order = orders.get(order_id)
        if (
            order is None
            or order.status != "SHIPPED"
            or check_address_change_eligibility(session, order_id=order_id).decision != "deny"
        ):
            errors.append("shipping_address: template requires refusal for an in-transit order")
    balances = {}
    stocks = {row.sku_id for row in db.sku_stocks}
    for sku_id in sorted(affected_skus - stocks):
        errors.append(f"sku_stocks: missing cancellation stock for {sku_id}")
    for stock in db.sku_stocks:
        sku = session.get(Sku, stock.sku_id)
        if sku is None:
            errors.append(f"sku_stocks {stock.sku_id}: unknown SKU")
        else:
            balances[stock.sku_id] = sku.available_stock
    for key in sorted(changed):
        if key not in orders or orders[key].user_id != scenario.user_persona.buyer_user_id:
            errors.append(f"expected_db_assertions: unknown or unowned target order {key}")
    for key in db.unchanged_order_ids:
        if key not in orders or key in changed:
            errors.append(f"unchanged_order_ids: unknown or conflicting order {key}")
    if db.expect_zero_business_writes and changed:
        errors.append("expect_zero_business_writes conflicts with expected business changes")
    return errors, balances


@contextmanager
def scenario_database() -> Iterator[tuple[Engine, Settings]]:
    """One migration per dataset; callers open a fresh session for each seed."""
    with TemporaryDirectory(prefix="shoppilot-scenario-") as tmp:
        url = URL.create("sqlite", database=str(Path(tmp) / "business.db")).render_as_string()
        settings = Settings(env="eval", db_url=url, checkpoint_db_path=Path(tmp) / "checkpoint.db")
        upgrade_head(url)
        engine = create_db_engine(url)
        try:
            yield engine, settings
        finally:
            engine.dispose()


def scenario_errors(session: Session, scenario: SimulationScenario) -> list[str]:
    errors = _after_sales_errors(session, scenario)
    order_errors, balances = resolve_order_changes(session, scenario)
    errors.extend(order_errors)
    for stock in scenario.expected_db_assertions.sku_stocks:
        if stock.sku_id in balances and balances[stock.sku_id] != stock.available_stock:
            errors.append(f"sku_stocks {stock.sku_id}: incorrect available_stock")
    persona = scenario.user_persona
    if session.get(User, persona.buyer_user_id) is None:
        errors.append("user_persona.buyer_user_id: unknown seed user")
    contexts = [persona.initial_entry_context]
    for event in persona.planned_events:
        contexts.append(event.entry_context)
        if event.trigger_turn > scenario.max_turns:
            errors.append("user_persona.planned_events: event falls outside max_turns")
    orders = {row.order_id for row in scenario.initial_db_seed.orders}
    if any(ctx and ctx.order_id and ctx.order_id not in orders for ctx in contexts):
        errors.append("user_persona: unknown entry_context order")
    return errors


def _validate(engine: Engine, settings: Settings, scenario: SimulationScenario) -> list[str]:
    try:
        with Session(engine) as session:
            reset_and_load_seed(session, scenario.initial_db_seed, settings)
            errors = scenario_errors(session, scenario)
    except (IntegrityError, ShopPilotDomainError) as exc:
        errors = [f"initial_db_seed: {exc}"]
    return [f"{scenario.scenario_id}: {error}" for error in errors]


def validate_scenario_consistency(scenario: SimulationScenario) -> list[str]:
    with scenario_database() as (engine, settings):
        return _validate(engine, settings, scenario)


class DatasetValidation(ReadModel):
    total: int
    passed: int
    errors: tuple[str, ...]


def benchmark_directory() -> Traversable:
    return _dataset_directory("benchmark")


def load_benchmark_manifest(directory: Traversable) -> BenchmarkDatasetManifest:
    return BenchmarkDatasetManifest.model_validate_json(
        directory.joinpath("manifest.json").read_bytes()
    )


def business_signature(scenario: SimulationScenario) -> str:
    """Compare input facts independent of row order, scenario labels and asserted results."""
    seed = scenario.initial_db_seed.model_dump(mode="json")
    for rows in seed.values():
        if isinstance(rows, list):
            rows.sort(key=lambda row: json.dumps(row, sort_keys=True))
    persona = scenario.user_persona
    return canonical_request_hash(
        {
            "seed": seed,
            "buyer": persona.buyer_user_id,
            "requests": sorted(r.model_dump_json() for r in persona.after_sales_requests),
            "entry": persona.initial_entry_context.model_dump()
            if persona.initial_entry_context
            else None,
            "events": [
                event.model_dump(mode="json", exclude={"instruction"})
                for event in persona.planned_events
            ],
        }
    )


def dataset_content_hash(entries: Iterable[Traversable]) -> str:
    # Universal newlines make the same release verifiable in CRLF and LF checkouts.
    return canonical_request_hash(
        {
            p.name: hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
            for p in entries
        }
    )


def _benchmark_errors(
    scenario: SimulationScenario,
    manifest: BenchmarkDatasetManifest,
    sources: dict[str, SimulationScenario],
    signatures: set[str],
) -> list[str]:
    errors = []
    provenance = scenario.provenance
    source = sources.get(provenance.source_template_id) if provenance else None
    if (
        source is None
        or provenance is None
        or manifest.template_ids.get(scenario.scenario_id) != source.scenario_id
        or provenance.dataset_version != manifest.dataset_version
        or source.category != scenario.category
        or source.expected_behavior_assertions != scenario.expected_behavior_assertions
        or source.user_persona.after_sales_requests != scenario.user_persona.after_sales_requests
    ):
        errors.append("provenance or template semantics disagree with manifest")
    if scenario.demo_preset is not None:
        errors.append("generated scenario carries a demo_preset")
    signature = business_signature(scenario)
    if signature in signatures:
        errors.append("duplicate business signature")
    signatures.add(signature)
    return [f"{scenario.scenario_id}: {error}" for error in errors]


def _validate_directory(
    root: Traversable, *, builtin: bool, manifest: BenchmarkDatasetManifest | None = None
) -> DatasetValidation:
    entries = _scenario_files(root.iterdir())
    seen: set[str] = set()
    errors: list[str] = []
    signatures: set[str] = set()
    categories: Counter[ScenarioCategory] = Counter()
    sources = (
        {s.scenario_id: s for s in _catalog(_seed_directory().iterdir(), builtin=True)}
        if manifest
        else {}
    )
    passed = 0
    with scenario_database() as (engine, settings):
        for path in entries:
            try:
                scenario = _catalog_entry(path, seen, builtin=builtin)
                categories[scenario.category] += 1
                failures = _validate(engine, settings, scenario)
                if manifest:
                    failures.extend(_benchmark_errors(scenario, manifest, sources, signatures))
            except (ValueError, yaml.YAMLError, OSError) as exc:
                failures = [f"{path.name}: {exc}"]
            errors.extend(failures)
            passed += int(not failures)
    if not entries:
        errors.append("No scenario files found.")
    if manifest:
        if len(entries) != manifest.total_scenarios:
            errors.append("manifest total_scenarios mismatch")
        if categories != manifest.category_counts or seen != manifest.template_ids.keys():
            errors.append("manifest category_counts or template_ids mismatch")
        if dataset_content_hash(entries) != manifest.content_hash:
            errors.append("manifest content_hash mismatch")
    return DatasetValidation(total=len(entries), passed=passed, errors=tuple(errors))


def validate_benchmark_dataset(directory: Traversable | None = None) -> DatasetValidation:
    root = benchmark_directory() if directory is None else directory
    try:
        manifest = load_benchmark_manifest(root)
    except (ValueError, OSError) as exc:
        return DatasetValidation(total=0, passed=0, errors=(f"manifest.json: {exc}",))
    return _validate_directory(root, builtin=True, manifest=manifest)


def validate_dataset(directory: Path | None = None) -> DatasetValidation:
    if directory is not None and (directory / "manifest.json").is_file():
        return validate_benchmark_dataset(directory)
    return _validate_directory(directory or _seed_directory(), builtin=directory is None)
