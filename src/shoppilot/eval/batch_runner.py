"""Schedule isolated benchmark trials and resume their persisted matrix."""

import asyncio
import hashlib
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from math import isfinite
from pathlib import Path
from shutil import rmtree
from urllib.request import url2pathname
from uuid import uuid4

from sqlalchemy import make_url
from sqlalchemy.util import asbool

from shoppilot.config import Settings
from shoppilot.contracts.ablation import BatchRunRecordDTO, SystemName, TrialRecordDTO
from shoppilot.eval.batch_inputs import BatchInputs
from shoppilot.eval.batch_store import BatchStore
from shoppilot.eval.batch_trial import (
    SimulatorFactory,
    SutFactory,
    TrialContext,
    default_simulator_factory,
    default_sut_factory,
    execute_trial,
)

type BatchProgress = Callable[[BatchRunRecordDTO, int, int], None]


def _database_path(db_url: str) -> Path | None:
    url = make_url(db_url)
    name = url.database
    if url.get_backend_name() != "sqlite" or not name or name == ":memory:":
        return None
    if name.startswith("file:") and asbool(url.query.get("uri")):
        if url.query.get("mode") == "memory" or name == "file::memory:":
            return None
        name = url2pathname(name.removeprefix("file:"))
    return Path(name).resolve()


@contextmanager
def _file_lock(path: Path, *, timeout: float, busy_message: str) -> Iterator[None]:
    # A transaction on a separate file holds an OS lock across trial commits and
    # releases it on process exit. Unlinking the file could split competing holders.
    with closing(sqlite3.connect(path, timeout=timeout, isolation_level=None)) as connection:
        try:
            connection.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                raise ValueError(busy_message) from exc
            raise
        yield


def control_database_path(settings: Settings) -> Path:
    db = _database_path(settings.eval_benchmark_db_url)
    if db is None:
        raise ValueError("The benchmark control database must be a SQLite file.")
    if db in {_database_path(settings.db_url), settings.checkpoint_db_path.resolve()}:
        raise ValueError("Use a separate benchmark control database.")
    return db


@contextmanager
def _open_run(settings: Settings, run_id: str) -> Iterator[tuple[BatchStore, Path]]:
    db = control_database_path(settings)
    directory = db.with_name(db.name + ".locks")
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(run_id.encode()).hexdigest()
    with _file_lock(
        directory / f"{key}.db", timeout=0, busy_message=f"Run {run_id} already running"
    ):
        with ExitStack() as stack:
            # Different batches may start together on a fresh control database.
            with _file_lock(
                directory / "schema.db", timeout=30, busy_message="Control database migration busy"
            ):
                store = stack.enter_context(BatchStore.open(settings.eval_benchmark_db_url))
            yield store, directory / f"{key}.trials"


@contextmanager
def _trial_workspace(root: Path) -> Iterator[None]:
    # The exclusive batch owner can reclaim directories left by a terminated worker.
    if root.resolve() != root:
        raise ValueError("Benchmark trial workspace must be a dedicated local directory.")
    root.mkdir(exist_ok=True)
    for orphan in root.glob("shoppilot-trial-*"):
        if orphan.resolve().parent != root or orphan.is_symlink() or orphan.is_junction():
            raise ValueError("Unexpected link in benchmark trial workspace.")
        rmtree(orphan)
    try:
        yield
    finally:
        root.rmdir()


def _validate_limits(concurrency: int | None, budget_usd: float | None) -> None:
    if concurrency is not None and (type(concurrency) is not int or concurrency < 1):
        raise ValueError("concurrency must be a positive integer")
    if budget_usd is not None and (
        isinstance(budget_usd, bool) or not isfinite(budget_usd) or budget_usd < 0
    ):
        raise ValueError("budget_usd must be finite and nonnegative")


async def _dispatch(
    store: BatchStore,
    run: BatchRunRecordDTO,
    inputs: BatchInputs,
    settings: Settings,
    workspace: Path,
    traces_dir: Path | None,
    skip_qa: bool,
    sut_factory: SutFactory | None,
    simulator_factory: SimulatorFactory | None,
    progress: BatchProgress | None,
) -> BatchRunRecordDTO:
    permits = asyncio.Semaphore(run.concurrency)
    stop = asyncio.Event()
    dispatch_blocked = False
    scenarios = {case.scenario_id: case for case in inputs.scenarios}
    sut = sut_factory or default_sut_factory
    buyer = simulator_factory or default_simulator_factory

    pending = []
    rows = store.list_trials(run.run_id)
    total = len(rows)
    for trial in rows:
        if trial.status in {"pending", "infra_error"}:
            if reason := inputs.skips.get(trial.scenario_id):
                store.skip(trial, reason)
            else:
                pending.append(trial)

    settled = total - len(pending)
    if progress:
        progress(run, settled, total)

    async def attempt(trial: TrialRecordDTO) -> None:
        nonlocal dispatch_blocked, settled
        async with permits:
            if stop.is_set():
                return
            try:
                claimed = store.claim(trial)
                if claimed is None:
                    dispatch_blocked = True
                    stop.set()
                    return
                ctx = TrialContext(
                    run.system_name,
                    scenarios[trial.scenario_id],
                    trial.trial_index,
                    claimed.attempt_count,
                    settings,
                    script=inputs.scripts.get(trial.scenario_id),
                    skip_qa=skip_qa,
                    temp_root=workspace,
                )
                path = None
                if traces_dir is not None:
                    path = (
                        traces_dir
                        / run.run_id
                        / run.system_name
                        / f"{trial.scenario_id}__t{trial.trial_index}.json"
                    )
                outcome = await asyncio.to_thread(execute_trial, ctx, sut, buyer, path)
                if not store.settle(
                    claimed,
                    result=outcome.result,
                    known_cost_usd=outcome.known_cost_usd,
                    has_unknown_cost=outcome.has_unknown_cost,
                    trace_path=outcome.trace_path,
                ):
                    raise RuntimeError(
                        "Claimed benchmark attempt lost ownership before settlement."
                    )
                settled += 1
                if progress:
                    progress(run, settled, total)
            except BaseException:
                stop.set()
                raise

    tasks = asyncio.gather(*(attempt(row) for row in pending), return_exceptions=True)
    cancelled = None
    while not tasks.done():
        try:
            await asyncio.shield(tasks)
        except asyncio.CancelledError as exc:
            # Worker threads cannot be cancelled. Retain ownership until their costs settle.
            stop.set()
            cancelled = exc
    result = store.finish(run.run_id, dispatch_blocked=dispatch_blocked)
    if cancelled is not None:
        raise cancelled
    for error in tasks.result():
        if isinstance(error, BaseException):
            raise error
    return result


async def run_benchmark_batch(
    dataset: Path,
    *,
    system_name: SystemName,
    settings: Settings,
    trials_per_scenario: int | None = None,
    concurrency: int | None = None,
    budget_usd: float | None = None,
    traces_dir: Path | None = None,
    skip_qa: bool = False,
    sut_factory: SutFactory | None = None,
    simulator_factory: SimulatorFactory | None = None,
    progress: BatchProgress | None = None,
) -> BatchRunRecordDTO:
    """Persist the full trial matrix before dispatching its first attempt."""
    trials = settings.eval_default_trials if trials_per_scenario is None else trials_per_scenario
    if type(trials) is not int or trials < 1:
        raise ValueError("trials_per_scenario must be a positive integer")
    if system_name not in ("shoppilot", "single_agent_react"):
        raise ValueError("Unknown benchmark system")
    concurrency = settings.eval_default_concurrency if concurrency is None else concurrency
    budget_usd = settings.eval_default_budget_usd if budget_usd is None else budget_usd
    _validate_limits(concurrency, budget_usd)
    dataset = Path(dataset).resolve()
    traces_dir = traces_dir.resolve() if traces_dir is not None else None
    inputs = BatchInputs.load(
        dataset,
        settings,
        system_name=system_name,
        custom_sut=sut_factory is not None,
        custom_simulator=simulator_factory is not None,
        traces_dir=traces_dir,
        skip_qa=skip_qa,
        budget_usd=budget_usd,
    )
    run_id = uuid4().hex
    with _open_run(settings, run_id) as (store, workspace):
        run = store.create_batch_run(
            run_id=run_id,
            system_name=system_name,
            sampling=inputs.sampling,
            dataset_version=inputs.dataset_version,
            dataset_path=str(dataset),
            scenarios=inputs.scenarios,
            trials_per_scenario=trials,
            concurrency=concurrency,
            budget_usd=budget_usd,
            config_json=inputs.config,
        )
        if progress:
            progress(run, 0, len(inputs.scenarios) * trials)
        with _trial_workspace(workspace):
            return await _dispatch(
                store,
                run,
                inputs,
                settings,
                workspace,
                traces_dir,
                skip_qa,
                sut_factory,
                simulator_factory,
                progress,
            )


async def resume_benchmark_batch(
    run_id: str,
    *,
    settings: Settings,
    concurrency: int | None = None,
    budget_usd: float | None = None,
    clear_budget: bool = False,
    sut_factory: SutFactory | None = None,
    simulator_factory: SimulatorFactory | None = None,
    progress: BatchProgress | None = None,
) -> BatchRunRecordDTO:
    """Acquire exclusive ownership and verify experiment inputs before changing any trial."""
    _validate_limits(concurrency, budget_usd)
    with _open_run(settings, run_id) as (store, workspace):
        run = store.get_run(run_id)
        location = run.config_json["traces_dir"]
        traces_dir = Path(location) if isinstance(location, str) else None
        skip_qa = run.config_json["skip_qa"] is True
        inputs = BatchInputs.load(
            Path(run.dataset_path),
            settings,
            system_name=run.system_name,
            custom_sut=sut_factory is not None,
            custom_simulator=simulator_factory is not None,
            traces_dir=traces_dir,
            skip_qa=skip_qa,
            expected_run=run,
            budget_usd=None
            if clear_budget
            else (run.budget_usd if budget_usd is None else budget_usd),
        )
        run = store.prepare_resume(
            run_id, budget_usd=budget_usd, concurrency=concurrency, clear_budget=clear_budget
        )
        with _trial_workspace(workspace):
            return await _dispatch(
                store,
                run,
                inputs,
                settings,
                workspace,
                traces_dir,
                skip_qa,
                sut_factory,
                simulator_factory,
                progress,
            )
