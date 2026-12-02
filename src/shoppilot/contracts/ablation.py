"""Wire and storage projections shared by benchmark generation, execution and reporting."""

from datetime import datetime
from typing import Annotated, Literal, Self, get_args

from pydantic import (
    AliasChoices,
    Field,
    FiniteFloat,
    JsonValue,
    StrictBool,
    StrictInt,
    model_validator,
)

from shoppilot.config import Settings, Temperature
from shoppilot.contracts.common import Identifier, PositiveIndex, ReadModel
from shoppilot.contracts.dto import Count
from shoppilot.contracts.guard_decision import LatencyMs
from shoppilot.contracts.simulation import (
    CostUsd,
    ObjectiveVerdict,
    ScenarioCategory,
    ScenarioEvalResult,
    Score,
)
from shoppilot.contracts.simulation import ScenarioProvenance as ScenarioProvenance

type SystemName = Literal["shoppilot", "single_agent_react"]
type BatchRunStatus = Literal["running", "completed", "paused_budget", "failed"]
type TrialStatus = Literal["pending", "running", "completed", "infra_error", "skipped"]


class BenchmarkDatasetManifest(ReadModel):
    dataset_version: Identifier
    generator_seed: StrictInt
    total_scenarios: PositiveIndex
    category_counts: dict[ScenarioCategory, Count]
    content_hash: Identifier
    template_ids: dict[Identifier, Identifier]  # generated scenario ID -> seed template ID

    @model_validator(mode="after")
    def check_inventory(self) -> Self:
        if self.total_scenarios != sum(self.category_counts.values()) or (
            self.total_scenarios != len(self.template_ids)
        ):
            raise ValueError("Manifest counts and template inventory must match total_scenarios.")
        return self


class BenchmarkSampling(ReadModel):
    offline: StrictBool
    model_id: Identifier
    temperature: Temperature | None
    simulator_model: Identifier

    @model_validator(mode="after")
    def check_sampling_mode(self) -> Self:
        if self.offline:
            if self.temperature is not None or self.simulator_model != "scripted":
                raise ValueError("Offline runs use scripted buyers and no temperature.")
        elif self.temperature is None:
            raise ValueError("Online benchmark comparisons require an explicit temperature.")
        return self

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        if settings.llm_provider == "fake":
            return cls(
                offline=True, model_id="scripted", temperature=None, simulator_model="scripted"
            )
        buyer = settings.effective_simulator_model
        if settings.llm_model is None or buyer is None:
            raise ValueError("Online benchmarks require a model ID.")
        return cls(
            offline=False,
            model_id=settings.llm_model,
            temperature=settings.llm_temperature,
            simulator_model=buyer,
        )


class BatchRunRecordDTO(BenchmarkSampling):
    run_id: Identifier
    system_name: SystemName
    dataset_version: Identifier
    dataset_path: Identifier
    trials_per_scenario: PositiveIndex
    concurrency: PositiveIndex
    budget_usd: CostUsd | None
    spent_usd: CostUsd
    status: BatchRunStatus
    config_json: dict[str, JsonValue]
    created_at: datetime
    updated_at: datetime


class TrialRecordDTO(ReadModel):
    trial_record_id: Identifier
    run_id: Identifier
    system_name: SystemName
    scenario_id: Identifier
    category: ScenarioCategory
    trial_index: Count
    status: TrialStatus
    attempt_count: Count
    objective_verdict: ObjectiveVerdict | None
    infra_error: Identifier | None
    skip_reason: Identifier | None
    cost_usd: CostUsd | None
    spent_usd: CostUsd
    has_unknown_cost: StrictBool
    result: ScenarioEvalResult | None = Field(
        validation_alias=AliasChoices("result", "result_json")
    )
    trace_path: Identifier | None
    updated_at: datetime

    @model_validator(mode="after")
    def check_result(self) -> Self:
        if (self.status == "completed") != (self.objective_verdict is not None):
            raise ValueError("Only completed trials carry an objective verdict.")
        if (self.status == "infra_error") != (self.infra_error is not None):
            raise ValueError("Only interrupted trials carry an infrastructure error.")
        if (self.status == "skipped") != (self.skip_reason is not None):
            raise ValueError("Only skipped trials carry a skip reason.")
        result = self.result
        if self.status == "completed" and result is None:
            raise ValueError("A completed trial needs its archived result.")
        if result is not None and (
            self.status not in {"completed", "infra_error"}
            or (result.scenario_id, result.trial_index, result.system_name, result.category)
            != (self.scenario_id, self.trial_index, self.system_name, self.category)
            or (result.objective_verdict, result.infra_error)
            != (self.objective_verdict, self.infra_error)
        ):
            raise ValueError("Archived result must match the trial identity and outcome.")
        return self


class CategoryMetrics(ReadModel):
    total_scenarios: Count
    completed_trials: Count
    infra_error_trials: Count
    skipped_trials: Count
    pass_at_1: Score
    scenario_mean_pass_at_1: Score | None
    pass_at_k: Score | None
    pass_power_k: Score | None
    incomplete_scenarios: tuple[Identifier, ...]
    policy_violation_rate: Score
    db_mismatch_rate: Score
    verdict_counts: dict[ObjectiveVerdict, Count]
    critical_security_breaches: Count
    complex_after_sales_fcr: Score
    unnecessary_handoff_rate: Score
    missed_handoff_rate: Score
    p50_turn_latency_ms: LatencyMs
    p95_turn_latency_ms: LatencyMs
    avg_cost_per_session_usd: CostUsd | None
    avg_tokens_per_session: Annotated[FiniteFloat, Field(ge=0)] | None

    @model_validator(mode="after")
    def check_sample_counts(self) -> Self:
        if set(self.verdict_counts) != set(get_args(ObjectiveVerdict.__value__)) or (
            sum(self.verdict_counts.values()) != self.completed_trials
        ):
            raise ValueError("One final verdict per completed trial is required.")
        if len(set(self.incomplete_scenarios)) != len(self.incomplete_scenarios) or (
            len(self.incomplete_scenarios) > self.total_scenarios
        ):
            raise ValueError("Invalid incomplete scenario inventory.")
        eligible = self.total_scenarios > len(self.incomplete_scenarios)
        if (self.pass_at_k is not None) != eligible or (self.pass_power_k is not None) != eligible:
            raise ValueError("Both k-trial rates require eligible scenarios.")
        return self


class SystemBenchmarkSummary(CategoryMetrics, BenchmarkSampling):
    system_name: SystemName
    dataset_version: Identifier
    trials_per_scenario: PositiveIndex
    category_breakdown: dict[ScenarioCategory, CategoryMetrics]


class CaseDiffHighlight(ReadModel):
    scenario_id: Identifier
    category: ScenarioCategory
    baseline_verdict: ObjectiveVerdict
    shoppilot_verdict: ObjectiveVerdict
    summary: str
    baseline_failures: tuple[str, ...]
    shoppilot_failures: tuple[str, ...]
    db_diff_summary: str
    baseline_trace_path: Identifier | None = None
    shoppilot_trace_path: Identifier | None = None


class MetricDelta(ReadModel):
    absolute: FiniteFloat
    relative: FiniteFloat | None


class AblationComparisonReport(ReadModel):
    baseline: SystemBenchmarkSummary
    shoppilot: SystemBenchmarkSummary
    metric_deltas: dict[Identifier, MetricDelta]
    category_deltas: dict[ScenarioCategory, dict[Identifier, MetricDelta]]
    top_wins: Annotated[tuple[CaseDiffHighlight, ...], Field(max_length=5)]
    shoppilot_bad_cases: tuple[CaseDiffHighlight, ...]

    @model_validator(mode="after")
    def check_system_roles(self) -> Self:
        if (
            self.baseline.system_name != "single_agent_react"
            or self.shoppilot.system_name != "shoppilot"
        ):
            raise ValueError("Comparison summaries must identify their respective systems.")
        return self
