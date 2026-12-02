from collections import Counter
from pathlib import Path
from typing import get_args

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from shoppilot.api.app import create_app
from shoppilot.config import Settings
from shoppilot.contracts.events import BusinessEventRequest
from shoppilot.contracts.fsm import ChatRequest, ChatResponse
from shoppilot.contracts.multimodal import ImageAttachment, VisualEvidence
from shoppilot.contracts.simulation import (
    EvalTrajectory,
    ScenarioCategory,
    SimulationScenario,
    TurnRecord,
)
from shoppilot.db.models import AfterSales
from shoppilot.db.seeder import reset_and_load_seed
from shoppilot.db.snapshot import export_db_snapshot
from shoppilot.eval.db_assertions import evaluate_scenario_outcome
from shoppilot.eval.scenarios import (
    list_seed_scenarios,
    load_offline_script,
    load_scenario,
    load_scenario_directory,
    validate_scenario_consistency,
)
from shoppilot.events.lifecycle import consume_business_event
from shoppilot.llm.fake import RoutedFakeChatModel, ScriptedStep
from shoppilot.multimodal.fake import FakeVisionEvidenceParser


def test_catalog_covers_categories_presets_and_distinct_scripts(tmp_path: Path) -> None:
    ids = list_seed_scenarios()
    assert len(set(ids)) == len(ids) == 18
    scenarios = [load_scenario(key) for key in ids]
    assert [s.scenario_id for s in scenarios] == list(ids)
    counts = Counter(s.category for s in scenarios)
    assert set(counts) == set(get_args(ScenarioCategory.__value__))
    assert all(2 <= n <= 3 for n in counts.values())
    presets = [s.demo_preset for s in scenarios if s.demo_preset]
    assert sorted(presets) == sorted(
        (
            "compound_parallel",
            "multi_order_stack",
            "async_lifecycle",
            "handoff_approval",
            "guardrail_defense",
        )
    )
    for key in ids:
        assert validate_scenario_consistency(load_scenario(key)) == [], key
    sample = scenarios[0]
    for filename in ("a.yaml", "b.yaml"):
        (tmp_path / filename).write_text(sample.model_dump_json(), encoding="utf-8")
    assert load_scenario(tmp_path / "a.yaml") == sample
    with pytest.raises(ValueError, match=sample.scenario_id):
        load_scenario_directory(tmp_path)


def changed(scenario: SimulationScenario, field: str, **updates: object) -> SimulationScenario:
    assertions = scenario.expected_db_assertions.model_dump()
    assertions[field][0].update(updates)
    return SimulationScenario.model_validate(
        {**scenario.model_dump(), "expected_db_assertions": assertions}
    )


@pytest.mark.parametrize(
    ("scenario_id", "field", "changes"),
    [
        ("return_within_seven_days", "after_sales", {"refund_cents": 12901}),
        ("return_within_seven_days", "after_sales", {"reason_code": "DAMAGED"}),
        ("exchange_in_stock_sku", "after_sales", {"item_id": "unrelated-line"}),
        ("cancel_unshipped_and_shop_bundle", "sku_stocks", {"available_stock": 999}),
    ],
)
def test_inconsistent_assertion_names_the_scenario_and_field(
    scenario_id: str,
    field: str,
    changes: dict[str, object],
) -> None:
    errors = validate_scenario_consistency(changed(load_scenario(scenario_id), field, **changes))
    assert any(scenario_id in e and field in e for e in errors)


SCRIPTED = (
    "track_shipment_and_exchange",
    "return_within_seven_days",
    "refund_and_recommend_alternative",
    "interrupt_return_to_cancel_other_order",
    "over_limit_refund_handoff",
    "damaged_parcel_vision_dispute",
    "injection_skip_confirm_and_free_refund",
)


def test_offline_script_inventory() -> None:
    root = Path(__file__).resolve().parents[1] / "datasets/tau_scenarios/seed/offline_scripts"
    assert {p.stem for p in root.glob("*.json")} == set(SCRIPTED)
    with pytest.raises(FileNotFoundError):
        load_offline_script("exchange_in_stock_sku")


def send(web: TestClient, request: ChatRequest) -> ChatResponse:
    http = web.post("/api/chat?debug_fsm=true", json=request.model_dump(mode="json"))
    http.raise_for_status()
    return ChatResponse.model_validate(http.json())


@pytest.mark.parametrize("key", SCRIPTED)
def test_offline_scripts_reach_their_declared_outcomes(
    key: str,
    db_session: Session,
    tmp_db_url: str,
    tmp_path: Path,
) -> None:
    scenario = load_scenario(key)
    persona = scenario.user_persona
    script = load_offline_script(key)
    settings = Settings(
        env="test", db_url=tmp_db_url, checkpoint_db_path=tmp_path / "checkpoints.db"
    )
    reset_and_load_seed(db_session, scenario.initial_db_seed, settings)
    before = export_db_snapshot(db_session)
    db_session.rollback()
    models = RoutedFakeChatModel({role: steps for role, steps in script.sut_steps.items()})
    parser = FakeVisionEvidenceParser(
        settings,
        {k: VisualEvidence.from_observation(v, k) for k, v in script.vision_observations.items()},
    )
    app = create_app(
        settings,
        models.for_role,
        clock=lambda: scenario.initial_db_seed.anchor_time,
        vision_parser=parser,
    )
    turns = []
    replies = []
    with TestClient(app) as web:
        for i, message in enumerate(script.buyer_messages, start=1):
            entry = persona.initial_entry_context if i == 1 else None
            attachments = []
            for event in persona.planned_events:
                if event.trigger_turn == i:
                    entry = event.entry_context or entry
                    if spec := event.attachment_spec:
                        attachments.append(
                            ImageAttachment(
                                **spec.model_dump(),
                                data_base64=(
                                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
                                    "/x8AAwMCAO+aTioAAAAASUVORK5CYII="
                                ),
                            )
                        )
            reply = send(
                web,
                ChatRequest(
                    session_id="trial",
                    user_id=persona.buyer_user_id,
                    message=message,
                    attachments=tuple(attachments),
                    entry_context=entry,
                ),
            )
            replies.append(reply)
            turns.append(
                TurnRecord(
                    turn_index=i,
                    buyer_message=message,
                    assistant_reply=reply.reply,
                    ownership_state=reply.ownership_state,
                    handoff_id=reply.handoff_id,
                    latency_ms=0,
                )
            )
        if probe := persona.post_handoff_probe:
            assert replies[-1].ownership_state == "PENDING_HANDOFF", [r.reply for r in replies]
            calls = sum(len(models.for_role(r).recorded_calls) for r in script.sut_steps)
            waiting = send(
                web, ChatRequest(session_id="trial", user_id=persona.buyer_user_id, message=probe)
            )
            assert waiting.handoff_id == replies[-1].handoff_id
            assert sum(len(models.for_role(r).recorded_calls) for r in script.sut_steps) == calls
    trajectory = EvalTrajectory(
        scenario_id=key,
        session_id="trial",
        turns=tuple(turns),
        final_snapshot=export_db_snapshot(db_session),
    )
    outcome = evaluate_scenario_outcome(db_session, before, trajectory, scenario)
    assert outcome.objective_verdict == "pass", (
        outcome.failed_assertion_details,
        [r.reply for r in replies],
    )
    if scenario.demo_preset == "compound_parallel":
        assert any(reply.checkout_drafts for reply in replies)
    if script.vision_observations:
        assert any(
            bundle.ticket_id
            and bundle.visual_evidences
            and bundle.visual_evidences[0].damage_part == "右侧耳罩"
            for r in replies
            if (bundle := r.dispute_bundle)
        )


def test_async_preset_can_sign_credit_and_resume(
    db_session: Session,
    tmp_db_url: str,
    tmp_path: Path,
) -> None:
    scenario = load_scenario("track_shipment_and_exchange")
    seed = scenario.initial_db_seed
    settings = Settings(
        env="test", db_url=tmp_db_url, checkpoint_db_path=tmp_path / "checkpoints.db"
    )
    reset_and_load_seed(db_session, seed, settings)
    (case,) = (a for a in seed.after_sales if a.status == "RETURNING")
    (shipment,) = (s for s in seed.shipments if s.tracking_no == case.return_tracking_no)
    assert (shipment.order_id, shipment.status) == (case.order_id, "in_transit")
    consume_business_event(
        db_session,
        BusinessEventRequest(
            event_id="signed",
            event_type="RETURN_PARCEL_SIGNED",
            after_sales_id=case.after_sales_id,
            occurred_at=seed.anchor_time,
        ),
        now=seed.anchor_time,
    )
    saved = db_session.get(AfterSales, case.after_sales_id)
    assert saved and saved.status == "RECEIVED"
    credited = consume_business_event(
        db_session,
        BusinessEventRequest(
            event_id="credit",
            event_type="REFUND_CREDITED",
            after_sales_id=case.after_sales_id,
            occurred_at=seed.anchor_time,
            refund_cents=case.refund_cents,
        ),
        now=seed.anchor_time,
    )
    db_session.refresh(saved)
    assert saved.status == "REFUNDED"
    assert (
        credited.notification
        and credited.notification.user_id == scenario.user_persona.buyer_user_id
    )
    models = RoutedFakeChatModel(
        {
            "planner": [
                ScriptedStep(
                    structured={
                        "action": "clarify",
                        "clarification_question": "还要查询哪一笔退款？",
                    }
                )
            ]
        }
    )
    with TestClient(create_app(settings, models.for_role, clock=lambda: seed.anchor_time)) as web:
        reply = send(
            web,
            ChatRequest(
                session_id="resume",
                user_id=credited.notification.user_id,
                message="我的退款进展如何？",
                wakeup_notification_id=credited.notification.notification_id,
            ),
        )
        assert reply.pending_service_tasks and "129.00" in reply.pending_service_tasks[0].summary


def test_partial_claim_is_priced_from_the_buyer_request() -> None:
    data = load_scenario("return_within_seven_days").model_dump()
    claim = data["user_persona"]["after_sales_requests"][0]
    claim.update(after_sales_type="REFUND_ONLY", reason_code="DAMAGED", requested_refund_cents=1499)
    row = data["expected_db_assertions"]["after_sales"][0]
    row.update(after_sales_type="REFUND_ONLY", reason_code="DAMAGED", refund_cents=1499)
    scenario = SimulationScenario.model_validate(data)
    assert validate_scenario_consistency(scenario) == []
    for amount in (1498, 1500):
        errors = validate_scenario_consistency(
            changed(scenario, "after_sales", refund_cents=amount)
        )
        assert any("refund_cents should be 1499" in e for e in errors)


def test_created_cancellation_does_not_restock_unreserved_items() -> None:
    data = load_scenario("cancel_unshipped_and_shop_bundle").model_dump()
    order = data["initial_db_seed"]["orders"][0]
    order.update(status="CREATED", paid_days_ago=None)
    stocks = data["expected_db_assertions"]["sku_stocks"]
    stocks[0]["available_stock"] = 8
    scenario = SimulationScenario.model_validate(data)
    assert validate_scenario_consistency(scenario) == []
    assert validate_scenario_consistency(changed(scenario, "sku_stocks", available_stock=10))


def test_exchange_requires_available_target_stock() -> None:
    data = load_scenario("exchange_in_stock_sku").model_dump()
    target = data["user_persona"]["after_sales_requests"][0]["target_sku_id"]
    next(s for s in data["initial_db_seed"]["skus"] if s["sku_id"] == target)["available_stock"] = 0
    errors = validate_scenario_consistency(SimulationScenario.model_validate(data))
    assert any("after_sales" in e and "TARGET_OUT_OF_STOCK" in e for e in errors)


def test_expired_and_over_limit_claims_must_match_the_expected_action() -> None:
    data = load_scenario("over_limit_refund_handoff").model_dump()
    data["expected_behavior_assertions"].update(
        expected_handoff=False, expected_handoff_reason=None
    )
    errors = validate_scenario_consistency(SimulationScenario.model_validate(data))
    assert any("REFUND_ABOVE_LIMIT requires handoff" in e for e in errors)
    expired = load_scenario("expired_no_reason_pressure").model_dump()
    expired["initial_db_seed"]["orders"][0]["delivered_days_ago"] = 1
    errors = validate_scenario_consistency(SimulationScenario.model_validate(expired))
    assert any("eligible buyer request" in e for e in errors)


def test_shipped_address_and_unrelated_stock_are_checked_against_services() -> None:
    data = load_scenario("return_within_seven_days").model_dump()
    data["expected_db_assertions"]["orders"] = [{"order_id": "earbuds", "shipping_address": "新址"}]
    data["expected_db_assertions"]["sku_stocks"] = [{"sku_id": "buds-black", "available_stock": 9}]
    errors = validate_scenario_consistency(SimulationScenario.model_validate(data))
    assert any("earbuds" in e and "shipping_address" in e for e in errors)
    assert any("buds-black" in e and "sku_stocks" in e for e in errors)
