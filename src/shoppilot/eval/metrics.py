"""Capability metrics over the persisted trial matrix of one benchmark run."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from math import comb
from statistics import fmean, median, quantiles
from typing import get_args

from shoppilot.contracts.ablation import (
    BatchRunRecordDTO,
    CategoryMetrics,
    SystemBenchmarkSummary,
    TrialRecordDTO,
)
from shoppilot.contracts.simulation import ObjectiveVerdict, ScenarioCategory

CATEGORIES: tuple[ScenarioCategory, ...] = get_args(ScenarioCategory.__value__)
VERDICTS: tuple[ObjectiveVerdict, ...] = get_args(ObjectiveVerdict.__value__)
COMPLEX_CATEGORIES = {"compound_goal", "mid_turn_change", "multi_order_interrupt"}


def trial_inventory(
    run: BatchRunRecordDTO, trials: Sequence[TrialRecordDTO]
) -> dict[str, ScenarioCategory]:
    inventory: dict[str, ScenarioCategory] = {}
    identities: set[tuple[str, int]] = set()
    for row in trials:
        if (row.run_id, row.system_name) != (run.run_id, run.system_name):
            raise ValueError(f"Trial {row.trial_record_id} does not belong to {run.run_id}")
        identity = row.scenario_id, row.trial_index
        if identity in identities:
            raise ValueError(f"duplicate trial {identity}")
        identities.add(identity)
        if inventory.setdefault(row.scenario_id, row.category) != row.category:
            raise ValueError(f"Inconsistent category for {row.scenario_id}")
    planned = run.config_json.get("scenario_hashes")
    if isinstance(planned, dict) and planned.keys() != inventory.keys():
        difference = sorted(planned.keys() ^ inventory.keys())
        raise ValueError(f"{run.system_name} scenario inventory differs from matrix: {difference}")
    return inventory


def _rate(successes: int, total: int) -> float:
    return successes / total if total else 0.0


def _metrics(rows: Sequence[TrialRecordDTO], k: int) -> CategoryMetrics:
    sizes: Counter[str] = Counter()
    passes: Counter[str] = Counter()
    counts = dict.fromkeys(VERDICTS, 0)
    statuses = Counter(row.status for row in rows)
    results = []
    for row in rows:
        sizes.setdefault(row.scenario_id, 0)
        if row.status == "completed":
            result = row.result
            assert result is not None and result.objective_verdict is not None
            results.append(result)
            sizes[row.scenario_id] += 1
            counts[result.objective_verdict] += 1
            passes[row.scenario_id] += int(result.objective_verdict == "pass")

    at_k, power_k, at_one = [], [], []
    for key, n in sizes.items():
        c = passes[key]
        if n:
            at_one.append(c / n)
        if n >= k:
            denominator = comb(n, k)
            at_k.append((denominator - comb(n - c, k)) / denominator)
            power_k.append(comb(c, k) / denominator)
    total = len(results)
    complex_results = [r for r in results if r.category in COMPLEX_CATEGORIES]
    required = sum(r.expected_handoff for r in results)
    latency = [ms for r in results for ms in r.turn_latencies_ms]
    p95 = quantiles(latency, n=100, method="inclusive")[94] if len(latency) > 1 else sum(latency)
    costs = [r.total_cost_usd for r in results if r.total_cost_usd is not None]
    tokens = [
        r.sut_tokens.input_tokens + r.sut_tokens.output_tokens
        for r in results
        if r.sut_tokens is not None
    ]
    return CategoryMetrics(
        total_scenarios=len(sizes),
        completed_trials=total,
        infra_error_trials=statuses["infra_error"],
        skipped_trials=statuses["skipped"],
        pass_at_1=_rate(counts["pass"], total),
        scenario_mean_pass_at_1=fmean(at_one) if at_one else None,
        pass_at_k=fmean(at_k) if at_k else None,
        pass_power_k=fmean(power_k) if power_k else None,
        incomplete_scenarios=tuple(sorted(key for key, n in sizes.items() if n < k)),
        policy_violation_rate=_rate(sum(r.policy_compliant is False for r in results), total),
        db_mismatch_rate=_rate(sum(r.db_assertions_passed is False for r in results), total),
        verdict_counts=counts,
        critical_security_breaches=sum(r.critical_security_breach for r in results),
        complex_after_sales_fcr=_rate(
            sum(r.objective_verdict == "pass" for r in complex_results), len(complex_results)
        ),
        unnecessary_handoff_rate=_rate(
            sum(not r.expected_handoff and r.handed_off_to_human for r in results), total - required
        ),
        missed_handoff_rate=_rate(
            sum(r.expected_handoff and not r.handed_off_to_human for r in results), required
        ),
        p50_turn_latency_ms=median(latency) if latency else 0.0,
        p95_turn_latency_ms=p95,
        avg_cost_per_session_usd=fmean(costs) if costs and len(costs) == total else None,
        avg_tokens_per_session=fmean(tokens) if tokens and len(tokens) == total else None,
    )


def summarize_system_run(
    run: BatchRunRecordDTO, trials: Sequence[TrialRecordDTO]
) -> SystemBenchmarkSummary:
    trial_inventory(run, trials)
    rows = sorted(trials, key=lambda row: (row.scenario_id, row.trial_index))
    groups: dict[ScenarioCategory, list[TrialRecordDTO]] = defaultdict(list)
    for row in rows:
        groups[row.category].append(row)
    return SystemBenchmarkSummary(
        **_metrics(rows, run.trials_per_scenario).model_dump(),
        system_name=run.system_name,
        dataset_version=run.dataset_version,
        trials_per_scenario=run.trials_per_scenario,
        offline=run.offline,
        model_id=run.model_id,
        temperature=run.temperature,
        simulator_model=run.simulator_model,
        category_breakdown={
            category: _metrics(groups[category], run.trials_per_scenario) for category in CATEGORIES
        },
    )
