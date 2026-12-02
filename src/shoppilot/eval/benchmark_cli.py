"""Command-line entry points for benchmark generation, execution and comparison."""

import argparse
import asyncio
import json
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import URL, create_engine

from shoppilot.config import Settings
from shoppilot.contracts.ablation import BatchRunRecordDTO, SystemName
from shoppilot.eval.artifacts import write_text_artifact
from shoppilot.eval.batch_runner import (
    control_database_path,
    resume_benchmark_batch,
    run_benchmark_batch,
)
from shoppilot.eval.batch_store import BatchStore
from shoppilot.eval.metrics import summarize_system_run
from shoppilot.eval.report import compare_benchmark_runs, render_ablation_markdown
from shoppilot.eval.scenario_gen import generate_benchmark_dataset
from shoppilot.eval.scenarios import benchmark_directory, validate_benchmark_dataset


@contextmanager
def _read_store(settings: Settings) -> Iterator[BatchStore]:
    path = control_database_path(settings)
    if not path.is_file():
        raise ValueError(f"Benchmark database does not exist: {path}")
    engine = create_engine(settings.eval_benchmark_db_url)
    try:
        yield BatchStore(engine)
    finally:
        engine.dispose()


def _summary(store: BatchStore, run: BatchRunRecordDTO) -> dict[str, object]:
    rows = store.list_trials(run.run_id)
    summary = summarize_system_run(run, rows)
    return dict(
        system_name=run.system_name,
        run_id=run.run_id,
        status=run.status,
        spent_usd=run.spent_usd,
        budget_usd=run.budget_usd,
        pause_reason=run.config_json.get("pause_reason"),
        has_unknown_cost=run.config_json.get("has_unknown_cost"),
        skip_reasons=dict(
            sorted(Counter(row.skip_reason for row in rows if row.skip_reason).items())
        ),
        summary=summary.model_dump(mode="json"),
    )


def _output(payload: str, path: Path | None) -> None:
    if path is not None:
        write_text_artifact(path, payload.rstrip("\n"))
    print(payload.rstrip("\n"))


def _settings(offline: bool, db: Path | None) -> Settings:
    settings = (
        Settings(llm_provider="fake", eval_qa_model=None, llm_guard_model=None)
        if offline
        else Settings()
    )
    if db is not None:
        url = URL.create("sqlite", database=str(db.resolve())).render_as_string()
        settings = settings.model_copy(update={"eval_benchmark_db_url": url})
    return settings


def benchmark_command(args: argparse.Namespace) -> int:
    if args.eval_action == "generate-scenarios":
        manifest = generate_benchmark_dataset(args.out, count=args.count, seed=args.seed)
        validation = validate_benchmark_dataset(args.out)
        if validation.errors:
            raise ValueError("; ".join(validation.errors))
        print(manifest.model_dump_json())
        return 0

    settings = _settings(getattr(args, "offline", False), args.db)
    control = control_database_path(settings)
    if args.out and args.out.resolve() in {
        control,
        Path(str(control) + "-wal"),
        Path(str(control) + "-shm"),
        Path(str(control) + "-journal"),
    }:
        raise ValueError("Output must be separate from the benchmark database.")
    if args.eval_action == "compare":
        with _read_store(settings) as store:
            a, b = store.get_run(args.baseline_run_id), store.get_run(args.shoppilot_run_id)
            report = compare_benchmark_runs(
                a, store.list_trials(a.run_id), b, store.list_trials(b.run_id)
            )
        _output(
            report.model_dump_json(indent=2)
            if args.format == "json"
            else render_ablation_markdown(report),
            args.out,
        )
        return 0
    if args.eval_action == "resume":
        with _read_store(settings) as store:
            previous = store.get_run(args.run_id)
        if previous.offline and not args.offline:
            settings = _settings(True, args.db)
        run = asyncio.run(
            resume_benchmark_batch(
                args.run_id,
                settings=settings,
                budget_usd=args.budget_usd,
                concurrency=args.concurrency,
            )
        )
        with _read_store(settings) as store:
            runs = [_summary(store, run)]
    else:
        if not args.offline and settings.llm_provider == "fake":
            raise ValueError("Configure an online model or use --offline.")
        dataset = args.dataset or benchmark_directory()
        if not isinstance(dataset, Path):
            raise ValueError("A persistent dataset directory is required. Specify --dataset.")
        systems: tuple[SystemName, ...] = (
            ("shoppilot", "single_agent_react") if args.system == "both" else (args.system,)
        )
        traces = Path(str(args.out) + ".traces") if args.out is not None else None
        runs = []
        for system in systems:
            run = asyncio.run(
                run_benchmark_batch(
                    dataset,
                    system_name=system,
                    settings=settings,
                    trials_per_scenario=args.trials,
                    concurrency=args.concurrency,
                    budget_usd=args.budget_usd,
                    skip_qa=args.skip_qa,
                    traces_dir=traces,
                )
            )
            with _read_store(settings) as store:
                runs.append(_summary(store, run))
    _output(json.dumps({"runs": runs}, ensure_ascii=False), args.out)
    return int(any(item["status"] != "completed" for item in runs))
