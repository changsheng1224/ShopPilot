"""Capture the inputs that a benchmark executor must reproduce on resume."""

import ntpath
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Self

from pydantic import JsonValue
from yaml import YAMLError

from shoppilot.config import Settings
from shoppilot.contracts.ablation import BatchRunRecordDTO, BenchmarkSampling, SystemName
from shoppilot.contracts.simulation import SimulationScenario
from shoppilot.eval.scenarios import (
    OfflineScript,
    _scenario_files,
    dataset_content_hash,
    load_benchmark_manifest,
    load_offline_script,
    load_scenario,
)
from shoppilot.eval.sut import TrialMeters
from shoppilot.services.idempotency import canonical_request_hash

# Explicitly select reproducibility settings so credentials, connection URLs and local DB
# paths never enter the archived configuration.
_EXECUTION_SETTINGS = {
    "eval_max_turns",
    "llm_model",
    "eval_simulator_model",
    "eval_qa_model",
    "llm_guard_model",
    "llm_vision_model",
    "llm_timeout_seconds",
    "llm_max_retries",
    "eval_input_cost_per_million_usd",
    "eval_output_cost_per_million_usd",
    "eval_simulator_input_cost_per_million_usd",
    "eval_simulator_output_cost_per_million_usd",
    "eval_qa_input_cost_per_million_usd",
    "eval_qa_output_cost_per_million_usd",
    "vision_confidence_threshold",
    "vision_max_image_bytes",
    "max_open_task_frames",
    "handoff_max_consecutive_clarifies",
    "handoff_sentiment_appease_turns",
    "suspended_confirm_ttl_seconds",
    "max_parallel_subtasks",
    "max_tool_steps_per_turn",
    "fsm_recursion_limit",
    "guardrail_max_input_chars",
    "guardrail_max_arg_chars",
    "guardrail_max_writes_per_session",
    "guardrail_output_max_regenerations",
}


def _unsafe_case_id(key: str) -> bool:
    path = PureWindowsPath(key)
    if path.name != key or key in {".", ".."}:
        return True
    if sys.version_info >= (3, 13):
        return ntpath.isreserved(key)
    return (
        path.is_reserved()
        or key.endswith((" ", "."))
        or re.search(r'[<>":|?*\x00-\x1f]', key) is not None
    )


def _read_cases(paths: list[Path]) -> tuple[SimulationScenario, ...]:
    seen: set[str] = set()
    cases = []
    for path in paths:
        try:
            case = load_scenario(path)
        except (ValueError, YAMLError) as exc:
            raise ValueError(f"{path.name}: invalid scenario: {exc}") from exc
        key = case.scenario_id
        if _unsafe_case_id(key):
            raise ValueError(f"{path.name}: unsafe scenario_id {key!r}")
        # Case-insensitive filesystems would alias the scripts and trajectories.
        if key.casefold() in seen:
            raise ValueError(f"{path.name}: duplicate scenario_id {key!r}")
        seen.add(key.casefold())
        cases.append(case)
    return tuple(sorted(cases, key=lambda case: case.scenario_id))


def _offline_inputs(
    dataset: Path,
    cases: tuple[SimulationScenario, ...],
    system_name: SystemName,
    *,
    custom_sut: bool,
    custom_simulator: bool,
) -> tuple[dict[str, OfflineScript], dict[str, str]]:
    scripts = {}
    skips = {}
    for case in cases:
        key = case.scenario_id
        if not (dataset / "offline_scripts" / f"{key}.json").is_file():
            if not (custom_sut and custom_simulator):
                skips[key] = "missing_offline_script"
            continue
        try:
            script = load_offline_script(key, scenario=case, directory=dataset)
        except ValueError as exc:
            raise ValueError(f"{key}: invalid offline script: {exc}") from exc
        scripts[key] = script
        if not custom_sut:
            if system_name == "single_agent_react" and not script.baseline_steps:
                skips[key] = "missing_baseline_steps"
            elif system_name == "shoppilot" and not any(script.sut_steps.values()):
                skips[key] = "missing_offline_script"
    return scripts, skips


@dataclass(frozen=True)
class BatchInputs:
    scenarios: tuple[SimulationScenario, ...]
    scripts: dict[str, OfflineScript]
    skips: dict[str, str]
    dataset_version: str
    config: dict[str, JsonValue]
    sampling: BenchmarkSampling

    @classmethod
    def load(
        cls,
        dataset: Path,
        settings: Settings,
        *,
        system_name: SystemName,
        custom_sut: bool,
        custom_simulator: bool,
        traces_dir: Path | None,
        skip_qa: bool,
        expected_run: BatchRunRecordDTO | None = None,
        budget_usd: float | None = None,
    ) -> Self:
        paths = [dataset / entry.name for entry in _scenario_files(dataset.iterdir())]
        cases = _read_cases(paths)
        sampling = BenchmarkSampling.from_settings(settings)
        scripts, skips = (
            _offline_inputs(
                dataset,
                cases,
                system_name,
                custom_sut=custom_sut,
                custom_simulator=custom_simulator,
            )
            if sampling.offline
            else ({}, {})
        )
        scenario_hashes = {
            case.scenario_id: canonical_request_hash(case.model_dump(mode="json")) for case in cases
        }
        manifest = (
            load_benchmark_manifest(dataset) if (dataset / "manifest.json").is_file() else None
        )
        config: dict[str, JsonValue] = settings.model_dump(mode="json", include=_EXECUTION_SETTINGS)
        config.update(
            traces_dir=str(traces_dir.resolve()) if traces_dir is not None else None,
            llm_base_url_hash=canonical_request_hash({"url": str(settings.llm_base_url)})
            if not sampling.offline and settings.llm_base_url is not None
            else None,
            skip_qa=skip_qa,
            custom_sut=custom_sut,
            custom_simulator=custom_simulator,
            scenario_hashes={**scenario_hashes},
            script_hashes={
                key: canonical_request_hash(script.model_dump(mode="json"))
                for key, script in scripts.items()
            },
            manifest_hash=canonical_request_hash(manifest.model_dump(mode="json"))
            if manifest
            else None,
        )
        version = (
            manifest.dataset_version if manifest else canonical_request_hash(dict(scenario_hashes))
        )
        inputs = cls(cases, scripts, skips, version, config, sampling)
        if expected_run is not None:
            inputs.check_resume(expected_run)
        if budget_usd is not None and not sampling.offline:
            meters = TrialMeters(settings)
            lanes = {"sut": meters.sut, "simulator": meters.simulator}
            if not skip_qa and settings.eval_qa_model:
                lanes["qa"] = meters.qa
            missing = [name for name, meter in lanes.items() if not meter.has_unit_rates]
            if missing:
                raise ValueError(
                    "Budget requires input and output USD rates for: " + ", ".join(missing)
                )
        if not cases:
            raise ValueError(f"No scenario files in {dataset}")
        if manifest:
            if dataset_content_hash(paths) != manifest.content_hash:
                raise ValueError("manifest.json: content_hash differs from scenario files")
            if Counter(c.category for c in cases) != manifest.category_counts:
                raise ValueError("manifest.json: category_counts differs from scenario inventory")
            for case in cases:
                provenance = case.provenance
                if (
                    provenance is None
                    or provenance.dataset_version != version
                    or manifest.template_ids.get(case.scenario_id) != provenance.source_template_id
                ):
                    raise ValueError(
                        f"manifest.json: inconsistent provenance for {case.scenario_id}"
                    )
        return inputs

    def check_resume(self, run: BatchRunRecordDTO) -> None:
        previous = {
            k: v
            for k, v in run.config_json.items()
            if k not in {"pause_reason", "has_unknown_cost"}
        }
        changed: list[str] = []
        for key in sorted(previous.keys() | self.config.keys()):
            old, new = previous.get(key), self.config.get(key)
            if key in previous and key in self.config and old == new:
                continue
            if (
                key in {"scenario_hashes", "script_hashes"}
                and isinstance(old, dict)
                and isinstance(new, dict)
            ):
                changed.extend(
                    f"{key}.{case}"
                    for case in sorted(old.keys() | new.keys())
                    if old.get(case) != new.get(case)
                )
            else:
                changed.append(key)
        if self.dataset_version != run.dataset_version:
            changed.append("dataset_version")
        for key, value in self.sampling.model_dump().items():
            if getattr(run, key) != value:
                changed.append(key)
        if changed:
            raise ValueError("Benchmark inputs changed: " + ", ".join(changed))
