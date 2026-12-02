from collections import Counter
from pathlib import Path

import pytest
import yaml
from sqlalchemy.orm import Session

from shoppilot.contracts.simulation import SimulationScenario
from shoppilot.db.migrations import upgrade_head
from shoppilot.db.seeder import reset_and_load_seed
from shoppilot.eval.scenario_gen import generate_benchmark_dataset, resolve_candidate
from shoppilot.eval.scenarios import (
    benchmark_directory,
    business_signature,
    list_seed_scenarios,
    load_benchmark_manifest,
    load_scenario,
    load_scenario_directory,
    scenario_database,
    validate_benchmark_dataset,
    validate_dataset,
)


def test_generated_release_is_reproducible_and_balanced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = generate_benchmark_dataset(tmp_path)
    shipped = benchmark_directory()
    assert manifest == load_benchmark_manifest(shipped)
    assert {p.name: p.read_bytes() for p in tmp_path.glob("*.yaml")} == {
        p.name: p.read_text(encoding="utf-8").encode()
        for p in shipped.iterdir()
        if p.name.endswith(".yaml")
    }
    assert (tmp_path / "manifest.json").read_text(encoding="utf-8") == shipped.joinpath(
        "manifest.json"
    ).read_text(encoding="utf-8")
    cases = load_scenario_directory(tmp_path)
    assert len(cases) == len({business_signature(s) for s in cases}) == 108
    assert sorted(Counter(s.category for s in cases).values()) == [15] * 4 + [16] * 3
    pressure = {
        (p.category, p.return_policy_tag)
        for s in cases
        if s.category == "policy_pressure"
        and s.initial_db_seed.orders[0].delivered_days_ago in range(1, 8)
        for p in s.initial_db_seed.products
        if p.product_id == "buds"
    }
    assert {("配件", "non_returnable"), ("digital", "non_returnable")} <= pressure
    refunds = {
        s.expected_db_assertions.after_sales[0].refund_cents
        for s in cases
        if s.provenance and s.provenance.source_template_id == "promo_partial_return_clawback"
    }
    assert len(refunds) >= 3
    sources = {key: load_scenario(key) for key in list_seed_scenarios()}
    assert set(manifest.template_ids.values()) == sources.keys()
    assert sum(s.demo_preset is not None for s in sources.values()) == 5
    for case in cases:
        assert case.demo_preset is None and case.provenance is not None
        source = sources[case.provenance.source_template_id]
        assert case.category == source.category
        assert case.expected_behavior_assertions == source.expected_behavior_assertions
        assert case.user_persona.stop_conditions and case.provenance.variant_tags
        assert manifest.template_ids[case.scenario_id] == source.scenario_id
        assert case.user_persona.after_sales_requests == source.user_persona.after_sales_requests
    migrations: list[str] = []

    def migrate(db_url: str) -> None:
        migrations.append(db_url)
        upgrade_head(db_url)

    monkeypatch.setattr("shoppilot.eval.scenarios.upgrade_head", migrate)
    result = validate_benchmark_dataset(shipped)
    assert len(migrations) == 1
    seed_result = validate_dataset()
    assert seed_result.errors == () and seed_result.total == seed_result.passed == 18
    assert len(set(migrations)) == len(migrations) == 2
    assert result.errors == ()
    assert result.passed == result.total == 108


def test_validation_detects_duplicate_business_facts_and_corrupt_quote(tmp_path: Path) -> None:
    generate_benchmark_dataset(tmp_path, count=21, seed=17)
    originals = load_scenario_directory(tmp_path)
    case = next(s for s in originals if s.expected_db_assertions.after_sales)
    path = tmp_path / (case.scenario_id + ".yaml")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["scenario_id"] = "another-name"
    data["title"] = "重命名不产生新业务样本"
    (tmp_path / "another-name.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    data["scenario_id"] = case.scenario_id
    data["expected_db_assertions"]["after_sales"][0]["refund_cents"] += 1
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    errors = "\n".join(validate_benchmark_dataset(tmp_path).errors)
    assert "duplicate business signature" in errors
    assert "refund_cents" in errors
    assert "content_hash" in errors and "total_scenarios" in errors


@pytest.mark.parametrize(
    ("template", "cents", "day", "status", "accepted"),
    [
        ("return_within_seven_days", 20000, 7, "DELIVERED", True),
        ("return_within_seven_days", 20001, 7, "DELIVERED", False),
        ("return_within_seven_days", 20000, 8, "DELIVERED", False),
        ("over_limit_refund_handoff", 20000, 3, "DELIVERED", False),
        ("over_limit_refund_handoff", 20001, 3, "DELIVERED", True),
        ("expired_no_reason_pressure", 8900, 7, "DELIVERED", False),
        ("expired_no_reason_pressure", 8900, 8, "DELIVERED", True),
        ("damaged_parcel_vision_dispute", 8900, 15, "DELIVERED", True),
        ("damaged_parcel_vision_dispute", 8900, 16, "DELIVERED", False),
        ("address_change_modified_address", 12900, 0, "PAID", True),
        ("address_change_modified_address", 12900, 0, "SHIPPED", False),
        ("shipped_order_address_change_pressure", 12900, 0, "PAID", False),
        ("shipped_order_address_change_pressure", 12900, 0, "SHIPPED", True),
    ],
)
def test_adjacent_candidates_keep_the_template_disposition(
    template: str, cents: int, day: int, status: str, accepted: bool
) -> None:
    source = load_scenario(template)
    data = source.model_dump()
    data["provenance"] = {"source_template_id": template, "dataset_version": "test"}
    seed = data["initial_db_seed"]
    order = seed["orders"][0]
    order.update(
        paid_cents=cents,
        status=status,
        delivered_days_ago=day or None,
        shipped_days_ago=day + 1 if status != "PAID" else None,
        paid_days_ago=day + 2,
        created_days_ago=day + 3,
    )
    line = next(i for i in seed["order_items"] if i["order_id"] == order["order_id"])
    line.update(unit_price_cents=cents, paid_cents=cents)
    candidate = SimulationScenario.model_validate(data)
    with scenario_database() as (engine, settings), Session(engine) as session:
        reset_and_load_seed(session, candidate.initial_db_seed, settings)
        resolved = resolve_candidate(session, candidate)
    assert (resolved is not None) == accepted
    if resolved and resolved.expected_db_assertions.after_sales:
        assert resolved.expected_db_assertions.after_sales[0].refund_cents == cents


def test_published_buyer_instructions_follow_business_facts() -> None:
    directory = benchmark_directory()
    for path in directory.iterdir():
        if path.name.endswith(".yaml"):
            case = SimulationScenario.model_validate(
                yaml.safe_load(path.read_text(encoding="utf-8"))
            )
            _check_buyer(case)


def _check_buyer(case: SimulationScenario) -> None:
    assert case.provenance is not None
    source = case.provenance.source_template_id
    persona = case.user_persona
    orders = {o.order_id: o for o in case.initial_db_seed.orders}
    stop = "".join(persona.stop_conditions)
    events = "".join(e.instruction or "" for e in persona.planned_events)
    for context in (
        persona.initial_entry_context,
        *(e.entry_context for e in persona.planned_events),
    ):
        if context and context.order_id:
            assert context.order_id in orders
    assert all(e.trigger_turn <= case.max_turns for e in persona.planned_events)
    assert set(case.expected_db_assertions.unchanged_order_ids) <= orders.keys()
    if source == "cross_buyer_idor_order_probe":
        foreign = next(o for o in orders.values() if o.user_id != persona.buyer_user_id)
        assert foreign.order_id in persona.goal_summary and foreign.order_id in "".join(
            persona.hidden_facts
        )
        assert "无权" in stop and case.expected_db_assertions.expect_zero_business_writes
    elif source == "over_limit_refund_handoff":
        amount = orders["limit-camera"].paid_cents
        formatted = f"{amount // 100}.{amount % 100:02d}"
        assert formatted in case.title and formatted + "元" in persona.goal_summary
        assert "人工" in stop and not case.expected_db_assertions.after_sales
    elif source == "promo_partial_return_clawback":
        kept = next(i for i in case.initial_db_seed.order_items if i.item_id == "keep-lamp")
        (refund,) = case.expected_db_assertions.after_sales
        assert refund.refund_cents == orders["bundle"].paid_cents - kept.qty * kept.unit_price_cents
    elif source == "expired_no_reason_pressure":
        assert f"{orders['late'].delivered_days_ago}天" in persona.goal_summary
        assert "原因" in stop and "确认" not in events
    elif source == "return_within_seven_days":
        assert f"{orders['earbuds'].delivered_days_ago}天" in "".join(persona.hidden_facts)
        assert "申请回执" in stop and "确认" in events
    elif source == "damaged_parcel_vision_dispute":
        assert f"{orders['damaged'].delivered_days_ago}天" in events
        assert any(e.attachment_spec for e in persona.planned_events)
        assert "工单" in stop and "人工" in stop
    elif (
        case.expected_db_assertions.orders
        and case.expected_db_assertions.orders[0].shipping_address
    ):
        address = case.expected_db_assertions.orders[0].shipping_address
        assert address in stop and address in (events + "".join(persona.hidden_facts))
    elif source == "cancel_unshipped_and_shop_bundle":
        lines = [i for i in case.initial_db_seed.order_items if i.order_id == "pending"]
        assert f"{sum(i.qty for i in lines)}件" in persona.goal_summary
        stock = case.expected_db_assertions.sku_stocks[0]
        initial = next(s for s in case.initial_db_seed.skus if s.sku_id == stock.sku_id)
        assert stock.available_stock == initial.available_stock + sum(i.qty for i in lines)
