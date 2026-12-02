"""Short control-database transactions for persistent benchmark runs and attempts."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from math import isfinite
from sys import float_info
from typing import Self
from uuid import uuid4

from pydantic import JsonValue
from sqlalchemy import Engine, exists, func, or_, select, update
from sqlalchemy.orm import Session
from sqlalchemy.sql.selectable import Exists

from shoppilot.contracts.ablation import (
    BatchRunRecordDTO,
    BenchmarkSampling,
    SystemName,
    TrialRecordDTO,
)
from shoppilot.contracts.simulation import ScenarioEvalResult, SimulationScenario
from shoppilot.db.migrations import upgrade_head
from shoppilot.db.models import EvalBatchRun, EvalTrialRecord
from shoppilot.db.session import create_db_engine


def _unknown_cost(run_id: str) -> Exists:
    return exists().where(
        EvalTrialRecord.run_id == run_id, EvalTrialRecord.has_unknown_cost.is_(True)
    )


def _run(session: Session, run_id: str) -> EvalBatchRun:
    run = session.get(EvalBatchRun, run_id)
    if run is None:
        raise ValueError(f"Unknown benchmark run: {run_id}")
    return run


def _record(session: Session, run: EvalBatchRun) -> BatchRunRecordDTO:
    record = BatchRunRecordDTO.model_validate(run)
    unknown = bool(session.scalar(select(_unknown_cost(run.run_id))))
    return record.model_copy(
        update={"config_json": {**record.config_json, "has_unknown_cost": unknown}}
    )


class BatchStore:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    @classmethod
    @contextmanager
    def open(cls, db_url: str) -> Iterator[Self]:
        upgrade_head(db_url)
        engine = create_db_engine(db_url)
        try:
            yield cls(engine)
        finally:
            engine.dispose()

    def create_batch_run(
        self,
        *,
        run_id: str,
        system_name: SystemName,
        sampling: BenchmarkSampling,
        dataset_version: str,
        dataset_path: str,
        scenarios: Sequence[SimulationScenario],
        trials_per_scenario: int,
        concurrency: int,
        budget_usd: float | None,
        config_json: dict[str, JsonValue],
    ) -> BatchRunRecordDTO:
        if not scenarios:
            raise ValueError("A benchmark run needs at least one scenario")
        with Session(self._engine) as session, session.begin():
            run = EvalBatchRun(
                run_id=run_id,
                system_name=system_name,
                **sampling.model_dump(),
                dataset_version=dataset_version,
                dataset_path=dataset_path,
                trials_per_scenario=trials_per_scenario,
                concurrency=concurrency,
                budget_usd=budget_usd,
                spent_usd=0,
                status="running",
                config_json=config_json,
            )
            session.add(run)
            session.flush()
            session.add_all(
                EvalTrialRecord(
                    trial_record_id=uuid4().hex,
                    run_id=run_id,
                    system_name=system_name,
                    scenario_id=case.scenario_id,
                    category=case.category,
                    trial_index=index,
                    status="pending",
                )
                for case in sorted(scenarios, key=lambda s: s.scenario_id)
                for index in range(trials_per_scenario)
            )
            return _record(session, run)

    def get_run(self, run_id: str) -> BatchRunRecordDTO:
        with Session(self._engine) as session:
            return _record(session, _run(session, run_id))

    def list_trials(self, run_id: str) -> tuple[TrialRecordDTO, ...]:
        with Session(self._engine) as session:
            rows = session.scalars(
                select(EvalTrialRecord)
                .where(EvalTrialRecord.run_id == run_id)
                .order_by(EvalTrialRecord.scenario_id, EvalTrialRecord.trial_index)
            )
            return tuple(TrialRecordDTO.model_validate(row) for row in rows)

    def prepare_resume(
        self,
        run_id: str,
        *,
        budget_usd: float | None = None,
        concurrency: int | None = None,
        clear_budget: bool = False,
    ) -> BatchRunRecordDTO:
        """Called only by the exclusive executor, after the previous worker has exited."""
        if clear_budget and budget_usd is not None:
            raise ValueError("--clear-budget and --budget-usd are mutually exclusive")
        with Session(self._engine) as session, session.begin():
            session.execute(
                update(EvalTrialRecord)
                .where(EvalTrialRecord.run_id == run_id, EvalTrialRecord.status == "running")
                .values(
                    status="infra_error",
                    infra_error="Worker exited before settlement",
                    has_unknown_cost=True,
                )
            )
            run = _run(session, run_id)
            if clear_budget or budget_usd is not None:
                run.budget_usd = budget_usd
            if concurrency is not None:
                run.concurrency = concurrency
            run.status = "running"
            run.config_json = {k: v for k, v in run.config_json.items() if k != "pause_reason"}
            session.flush()
            return _record(session, run)

    def claim(self, trial: TrialRecordDTO) -> TrialRecordDTO | None:
        # SQLite serializes this write with settlements. No read/modify/write window between
        # the budget check and the transition. The old attempt number fences stale queue entries.
        # Each settlement can round one REAL addition. The number of claims bounds how many
        # terms contributed, including earlier retries, without assuming a dollar scale.
        claims = (
            select(func.sum(EvalTrialRecord.attempt_count))
            .where(EvalTrialRecord.run_id == trial.run_id)
            .correlate(None)
            .scalar_subquery()
        )
        limit = EvalBatchRun.budget_usd * (1 - claims * float_info.epsilon)
        can_dispatch = (
            select(EvalBatchRun.run_id)
            .where(
                EvalBatchRun.run_id == trial.run_id,
                EvalBatchRun.status == "running",
                or_(
                    EvalBatchRun.budget_usd.is_(None),
                    (EvalBatchRun.spent_usd < limit) & ~_unknown_cost(trial.run_id).correlate(None),
                ),
            )
            .exists()
        )
        with Session(self._engine) as session, session.begin():
            row = session.scalar(
                update(EvalTrialRecord)
                .where(
                    EvalTrialRecord.trial_record_id == trial.trial_record_id,
                    EvalTrialRecord.run_id == trial.run_id,
                    EvalTrialRecord.attempt_count == trial.attempt_count,
                    EvalTrialRecord.status.in_(("pending", "infra_error")),
                    can_dispatch,
                )
                .values(
                    status="running",
                    attempt_count=EvalTrialRecord.attempt_count + 1,
                    infra_error=None,
                    result_json=None,
                    cost_usd=None,
                    trace_path=None,
                )
                .returning(EvalTrialRecord)
                .execution_options(synchronize_session=False)
            )
            return TrialRecordDTO.model_validate(row) if row is not None else None

    def skip(self, trial: TrialRecordDTO, reason: str) -> bool:
        if not reason.strip():
            raise ValueError("Missing offline skip reason")
        with Session(self._engine) as session, session.begin():
            key = session.scalar(
                update(EvalTrialRecord)
                .where(
                    EvalTrialRecord.trial_record_id == trial.trial_record_id,
                    EvalTrialRecord.run_id == trial.run_id,
                    EvalTrialRecord.attempt_count == trial.attempt_count,
                    EvalTrialRecord.status.in_(("pending", "infra_error")),
                )
                .values(
                    status="skipped",
                    skip_reason=reason,
                    infra_error=None,
                    trace_path=None,
                    result_json=None,
                )
                .returning(EvalTrialRecord.trial_record_id)
            )
            return key is not None

    def settle(
        self,
        attempt: TrialRecordDTO,
        *,
        result: ScenarioEvalResult | None,
        known_cost_usd: float,
        has_unknown_cost: bool,
        trace_path: str | None = None,
        infra_error: str | None = None,
    ) -> bool:
        if not isfinite(known_cost_usd) or known_cost_usd < 0:
            raise ValueError("Attempt cost must be finite and nonnegative")
        if result is not None and (
            result.scenario_id,
            result.trial_index,
            result.system_name,
            result.category,
        ) != (attempt.scenario_id, attempt.trial_index, attempt.system_name, attempt.category):
            raise ValueError("Attempt and result identities differ")
        error = result.infra_error if result is not None else infra_error
        if result is None and not (error and error.strip()):
            raise ValueError("A missing result requires an infrastructure error")
        if result is not None and infra_error is not None and infra_error != error:
            raise ValueError("Conflicting infrastructure errors")
        with Session(self._engine) as session, session.begin():
            run_id = session.scalar(
                update(EvalTrialRecord)
                .where(
                    EvalTrialRecord.trial_record_id == attempt.trial_record_id,
                    EvalTrialRecord.run_id == attempt.run_id,
                    EvalTrialRecord.status == "running",
                    EvalTrialRecord.attempt_count == attempt.attempt_count,
                )
                .values(
                    status="infra_error" if error is not None else "completed",
                    objective_verdict=result.objective_verdict if result else None,
                    infra_error=error,
                    cost_usd=None if has_unknown_cost else known_cost_usd,
                    spent_usd=EvalTrialRecord.spent_usd + known_cost_usd,
                    has_unknown_cost=True if has_unknown_cost else EvalTrialRecord.has_unknown_cost,
                    trace_path=trace_path,
                    result_json=result.model_dump(mode="json") if result else None,
                )
                .returning(EvalTrialRecord.run_id)
            )
            if run_id is None:
                return False
            session.execute(
                update(EvalBatchRun)
                .where(EvalBatchRun.run_id == run_id)
                .values(spent_usd=EvalBatchRun.spent_usd + known_cost_usd)
            )
            return True

    def finish(self, run_id: str, *, dispatch_blocked: bool = False) -> BatchRunRecordDTO:
        """Resolve the batch after all in-flight attempts have settled."""
        with Session(self._engine) as session, session.begin():
            run = _run(session, run_id)
            unknown = bool(session.scalar(select(_unknown_cost(run_id))))
            statuses = set(
                session.scalars(
                    select(EvalTrialRecord.status)
                    .where(EvalTrialRecord.run_id == run_id)
                    .distinct()
                )
            )
            unfinished = statuses - {"completed", "skipped"}
            reason: str | None = None
            if run.budget_usd is not None and unknown:
                reason = "unknown_cost"
            elif unfinished and dispatch_blocked and run.budget_usd is not None:
                reason = "budget_exhausted"
            run.status = "paused_budget" if reason else ("failed" if unfinished else "completed")
            run.config_json = {
                **run.config_json,
                "has_unknown_cost": unknown,
                "pause_reason": reason,
            }
            session.flush()
            return BatchRunRecordDTO.model_validate(run)
