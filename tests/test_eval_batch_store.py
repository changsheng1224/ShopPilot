from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from shoppilot.config import Settings
from shoppilot.contracts.ablation import BenchmarkSampling, TrialRecordDTO
from shoppilot.contracts.simulation import ScenarioEvalResult
from shoppilot.eval.batch_store import BatchStore
from shoppilot.eval.scenarios import load_scenario


def create(store: BatchStore, trials: int = 1, budget: float | None = None) -> None:
    store.create_batch_run(
        run_id="experiment",
        system_name="shoppilot",
        sampling=BenchmarkSampling.from_settings(Settings(llm_provider="fake")),
        dataset_version="demo",
        dataset_path="scenarios",
        scenarios=[load_scenario("return_within_seven_days")],
        trials_per_scenario=trials,
        concurrency=4,
        budget_usd=budget,
        config_json={},
    )


def passed(trial: TrialRecordDTO) -> ScenarioEvalResult:
    return ScenarioEvalResult(
        scenario_id=trial.scenario_id,
        category=trial.category,
        system_name=trial.system_name,
        trial_index=trial.trial_index,
        turns=1,
        db_assertions_passed=True,
        policy_compliant=True,
        objective_verdict="pass",
        critical_security_breach=False,
        expected_handoff=False,
        handed_off_to_human=False,
    )


def test_four_concurrent_settlements_and_redelivery_charge_once(tmp_db_url: str) -> None:
    with BatchStore.open(tmp_db_url) as store:
        create(store, trials=4)
        gate = Barrier(4)

        def complete(trial: TrialRecordDTO) -> None:
            claim = store.claim(trial)
            assert claim is not None
            gate.wait(timeout=10)
            charge = (claim.trial_index + 1) / 10
            assert store.settle(
                claim, result=passed(claim), known_cost_usd=charge, has_unknown_cost=False
            )
            assert not store.settle(
                claim, result=passed(claim), known_cost_usd=charge, has_unknown_cost=False
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(complete, store.list_trials("experiment")))
        final = store.finish("experiment")
        assert final.status == "completed"
        assert final.spent_usd == pytest.approx(1)
        assert sum(t.spent_usd for t in store.list_trials("experiment")) == pytest.approx(1)


def test_lost_worker_marks_cost_unknown_and_fences_late_result(tmp_db_url: str) -> None:
    with BatchStore.open(tmp_db_url) as store:
        create(store)
        (initial,) = store.list_trials("experiment")
        first = store.claim(initial)
        assert first is not None
        assert store.settle(
            first, result=None, infra_error="timeout", known_cost_usd=0.2, has_unknown_cost=False
        )
        assert store.finish("experiment").status == "failed"
        store.prepare_resume("experiment")
        (partial,) = store.list_trials("experiment")
        lost = store.claim(partial)
        assert lost is not None and lost.attempt_count == 2
    with BatchStore.open(tmp_db_url) as reopened:
        reopened.prepare_resume("experiment")
        (recovered,) = reopened.list_trials("experiment")
        assert recovered.status == "infra_error" and recovered.has_unknown_cost
        assert not reopened.settle(
            lost, result=passed(lost), known_cost_usd=123.0, has_unknown_cost=False
        )
        retry = reopened.claim(recovered)
        assert retry is not None and retry.attempt_count == 3
        assert not reopened.settle(
            lost, result=passed(lost), known_cost_usd=123.0, has_unknown_cost=False
        )
        assert reopened.settle(
            retry, result=passed(retry), known_cost_usd=0.3, has_unknown_cost=False
        )
        final = reopened.finish("experiment")
        assert final.status == "completed" and final.config_json["has_unknown_cost"] is True
        (done,) = reopened.list_trials("experiment")
        assert done.cost_usd == 0.3 and done.spent_usd == final.spent_usd == 0.5
        assert done.has_unknown_cost and done.result == passed(done)


def test_last_failed_attempt_at_budget_only_pauses_when_retry_claim_is_blocked(
    tmp_db_url: str,
) -> None:
    with BatchStore.open(tmp_db_url) as store:
        create(store, budget=0.5)
        (trial,) = store.list_trials("experiment")
        attempt = store.claim(trial)
        assert attempt is not None
        assert store.settle(
            attempt, result=None, infra_error="timeout", known_cost_usd=0.5, has_unknown_cost=False
        )

        failed = store.finish("experiment")
        assert (failed.status, failed.config_json["pause_reason"]) == ("failed", None)

        store.prepare_resume("experiment")
        (retry,) = store.list_trials("experiment")
        assert store.claim(retry) is None
        paused = store.finish("experiment", dispatch_blocked=True)
        assert (paused.status, paused.config_json["pause_reason"]) == (
            "paused_budget",
            "budget_exhausted",
        )
        assert paused.spent_usd == failed.spent_usd == 0.5


def test_repeated_decimal_charges_block_the_next_claim_at_budget(tmp_db_url: str) -> None:
    with BatchStore.open(tmp_db_url) as store:
        create(store, trials=101, budget=10.0)
        *funded, final = store.list_trials("experiment")
        for trial in funded:
            attempt = store.claim(trial)
            assert attempt is not None
            assert store.settle(
                attempt, result=passed(attempt), known_cost_usd=0.1, has_unknown_cost=False
            )
        assert store.claim(final) is None
        paused = store.finish("experiment", dispatch_blocked=True)
        assert paused.status == "paused_budget" and paused.spent_usd == pytest.approx(10)
