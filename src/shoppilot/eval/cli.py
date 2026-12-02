"""Console interface for dataset validation and isolated commerce trials."""

import argparse
import asyncio
import json
import sqlite3
import sys
from functools import partial
from pathlib import Path

import yaml
from alembic.util.exc import CommandError
from sqlalchemy.exc import SQLAlchemyError

from shoppilot.config import Settings
from shoppilot.contracts.errors import ShopPilotDomainError
from shoppilot.contracts.simulation import EvalTrajectory, ScenarioEvalResult, SimulationScenario
from shoppilot.eval.artifacts import write_text_artifact
from shoppilot.eval.runner import run_scenario
from shoppilot.eval.scenarios import (
    DatasetValidation,
    OfflineScript,
    list_scripted_scenarios,
    list_seed_scenarios,
    load_offline_script,
    load_scenario,
    validate_benchmark_dataset,
    validate_dataset,
)
from shoppilot.eval.simulator import LlmUserSimulator, ScriptedUserSimulator, UserSimulatorProtocol
from shoppilot.eval.sut import EvidenceCollectionError, ShopPilotSut


def _save_trace(directory: Path, trace: EvalTrajectory) -> None:
    write_text_artifact(directory / f"{trace.scenario_id}.json", trace.model_dump_json())


def _run_one(
    scenario: SimulationScenario,
    settings: Settings,
    script: OfflineScript | None,
    args: argparse.Namespace,
) -> ScenarioEvalResult:
    record = None
    if args.out is not None:
        out: Path = args.out
        directory = out.with_suffix(".traces")
        if directory == out:
            directory = out.with_name(out.name + ".traces")
        record = partial(_save_trace, directory)
    with ShopPilotSut.open(scenario, settings, script=script) as sut:
        simulator: UserSimulatorProtocol = (
            ScriptedUserSimulator(script)
            if script is not None
            else LlmUserSimulator(settings, sut.meters.simulator)
        )
        return asyncio.run(
            run_scenario(
                scenario,
                sut,
                simulator,
                settings=settings,
                max_turns=args.max_turns,
                skip_qa=args.skip_qa,
                record_trajectory=record,
            )
        )


def _run(args: argparse.Namespace) -> int:
    settings = (
        Settings(llm_provider="fake", eval_qa_model=None, llm_guard_model=None)
        if args.offline
        else Settings()
    )
    if not args.offline and settings.llm_provider == "fake":
        raise ValueError("Configure an online model or use --offline with a scripted scenario.")
    scripted = list_scripted_scenarios() if args.offline else set()
    results: list[ScenarioEvalResult] = []
    skipped = []
    for source in list_seed_scenarios() if args.all else (args.scenario,):
        scenario = load_scenario(source)
        key = scenario.scenario_id
        if Path(key).name != key or key in {".", ".."}:
            raise ValueError("Expected a scenario_id without path components.")
        if args.offline and key not in scripted:
            if not args.all:
                raise ValueError(f"{key}: missing offline script")
            skipped.append({"scenario_id": key, "reason": "missing_offline_script"})
            continue
        script = load_offline_script(key, scenario=scenario) if args.offline else None
        results.append(_run_one(scenario, settings, script, args))
    if args.all:
        payload = json.dumps(
            {"results": [r.model_dump(mode="json") for r in results], "skipped": skipped},
            ensure_ascii=False,
        )
    else:
        payload = results[0].model_dump_json()
    if args.out is not None:
        write_text_artifact(args.out, payload)
    print(payload)
    return int(not results or any(r.objective_verdict != "pass" for r in results))


def eval_command(args: argparse.Namespace) -> int:
    validating = args.eval_action in {"validate", "validate-scenarios"}
    try:
        if validating:
            report = (
                validate_dataset(args.dataset)
                if args.eval_action == "validate"
                else validate_benchmark_dataset(args.dataset)
            )
            print(report.model_dump_json())
            return int(bool(report.errors))
        if args.eval_action == "run":
            return _run(args)
        from shoppilot.eval.benchmark_cli import benchmark_command

        return benchmark_command(args)
    except (SQLAlchemyError, sqlite3.Error, CommandError):
        error = "Evaluation database or migration unavailable."
    except (
        OSError,
        ValueError,
        yaml.YAMLError,
        ShopPilotDomainError,
        EvidenceCollectionError,
    ) as exc:
        error = str(exc)
    if validating:
        print(DatasetValidation(total=0, passed=0, errors=(error,)).model_dump_json())
    else:
        print(error, file=sys.stderr)
    return 1
