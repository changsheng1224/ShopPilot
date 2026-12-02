import asyncio
import json
import multiprocessing
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from multiprocessing.connection import Connection
from pathlib import Path
from shutil import copyfile

import pytest
from sqlalchemy import URL, select
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.db.models import EvalBatchRun, EvalTrialRecord
from shoppilot.db.session import create_db_engine
from shoppilot.eval.batch_runner import resume_benchmark_batch, run_benchmark_batch
from shoppilot.eval.batch_trial import TrialContext
from shoppilot.eval.sut import ShopPilotSut


def _fixture(tmp_path: Path) -> tuple[Path, Settings]:
    source = Path(__file__).resolve().parents[1] / "datasets/tau_scenarios/seed"
    dataset = tmp_path / "cases"
    scripts = dataset / "offline_scripts"
    scripts.mkdir(parents=True)
    name = "return_within_seven_days"
    copyfile(source / f"{name}.yaml", dataset / f"{name}.yaml")
    copyfile(source / "offline_scripts" / f"{name}.json", scripts / f"{name}.json")
    control = URL.create("sqlite", database=str(tmp_path / "control.db")).render_as_string()
    return dataset, Settings(eval_benchmark_db_url=control, llm_provider="fake")


def _hold_active_trial(dataset: Path, db_url: str, channel: Connection) -> None:
    @contextmanager
    def waiting(ctx: TrialContext) -> Iterator[ShopPilotSut]:
        root = ctx.temp_root or dataset.parent
        with ShopPilotSut.open(
            ctx.scenario, ctx.settings, script=ctx.script, temp_root=root
        ) as sut:
            (database,) = root.glob("shoppilot-trial-*/business.db")
            channel.send(database)
            channel.recv()
            yield sut

    asyncio.run(
        run_benchmark_batch(
            dataset,
            system_name="shoppilot",
            settings=Settings(eval_benchmark_db_url=db_url, llm_provider="fake"),
            trials_per_scenario=1,
            budget_usd=1.0,
            sut_factory=waiting,
        )
    )


def test_other_process_cannot_take_active_attempt_but_crash_releases_it(tmp_path: Path) -> None:
    dataset, settings = _fixture(tmp_path)
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    worker = context.Process(
        target=_hold_active_trial, args=(dataset, settings.eval_benchmark_db_url, child)
    )
    worker.start()
    child.close()
    engine = create_db_engine(settings.eval_benchmark_db_url)
    try:
        assert parent.poll(45)
        trial_db = Path(parent.recv())
        assert trial_db.is_file()
        with Session(engine) as session:
            run_id = session.scalars(select(EvalBatchRun.run_id)).one()
        with pytest.raises(ValueError, match="already running"):
            asyncio.run(resume_benchmark_batch(run_id, settings=settings))
        with Session(engine) as session:
            row = session.scalars(select(EvalTrialRecord)).one()
            assert (row.status, row.attempt_count, row.has_unknown_cost) == ("running", 1, False)
        worker.terminate()
        worker.join(15)
        assert not worker.is_alive() and trial_db.is_file()

        def recovered(ctx: TrialContext) -> AbstractContextManager[ShopPilotSut]:
            return ShopPilotSut.open(ctx.scenario, ctx.settings, script=ctx.script)

        resumed = asyncio.run(
            resume_benchmark_batch(run_id, settings=settings, sut_factory=recovered)
        )
        assert not trial_db.parent.exists()
        assert (
            resumed.status == "paused_budget"
            and resumed.config_json["pause_reason"] == "unknown_cost"
        )
        with Session(engine) as session:
            row = session.scalars(select(EvalTrialRecord)).one()
            assert (row.status, row.attempt_count, row.has_unknown_cost) == ("infra_error", 1, True)
        cleared = asyncio.run(
            resume_benchmark_batch(
                run_id, settings=settings, clear_budget=True, sut_factory=recovered
            )
        )
        assert cleared.status == "completed" and cleared.budget_usd is None
        assert cleared.config_json["has_unknown_cost"] is True
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join(15)
        parent.close()
        engine.dispose()


def test_resume_rejects_changed_input_or_rates_before_claim(tmp_path: Path) -> None:
    dataset, settings = _fixture(tmp_path)
    run = asyncio.run(
        run_benchmark_batch(
            dataset, system_name="shoppilot", settings=settings, trials_per_scenario=1, budget_usd=0
        )
    )
    assert run.status == "paused_budget"
    with pytest.raises(ValueError, match="eval_input_cost_per_million_usd"):
        asyncio.run(
            resume_benchmark_batch(
                run.run_id,
                settings=settings.model_copy(update={"eval_input_cost_per_million_usd": 0.5}),
                budget_usd=1.0,
            )
        )
    (script,) = (dataset / "offline_scripts").glob("*.json")
    original = script.read_text(encoding="utf-8")
    payload = json.loads(original)
    payload["buyer_messages"][0] += " 麻烦帮我处理。"
    script.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match=r"script_hashes\.return_within_seven_days"):
        asyncio.run(resume_benchmark_batch(run.run_id, settings=settings))
    script.write_text(original, encoding="utf-8")
    (path,) = dataset.glob("*.yaml")
    path.write_text(
        path.read_text(encoding="utf-8").replace("签收三天后整件退货", "更换目标"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="return_within_seven_days"):
        asyncio.run(resume_benchmark_batch(run.run_id, settings=settings))
    engine = create_db_engine(settings.eval_benchmark_db_url)
    try:
        with Session(engine) as session:
            row = session.scalars(select(EvalTrialRecord)).one()
            assert (row.status, row.attempt_count) == ("pending", 0)
            assert session.get_one(EvalBatchRun, run.run_id).budget_usd == 0
    finally:
        engine.dispose()


def test_online_sampling_changes_require_a_new_run(tmp_path: Path) -> None:
    dataset, settings = _fixture(tmp_path)
    settings = settings.model_copy(
        update={
            "llm_provider": "openai_compatible",
            "llm_model": "candidate",
            "llm_temperature": 0.2,
            "eval_simulator_model": "buyer",
        }
    )
    with pytest.raises(ValueError, match="rate"):
        asyncio.run(
            run_benchmark_batch(dataset, settings=settings, system_name="shoppilot", budget_usd=1)
        )
    assert not (tmp_path / "control.db").exists()
    settings = settings.model_copy(
        update={
            "eval_input_cost_per_million_usd": 1.0,
            "eval_output_cost_per_million_usd": 1.0,
            "eval_simulator_input_cost_per_million_usd": 1.0,
            "eval_simulator_output_cost_per_million_usd": 1.0,
        }
    )
    # A zero budget exercises the online sampling contract without sending a request.
    run = asyncio.run(
        run_benchmark_batch(
            dataset, settings=settings, system_name="shoppilot", budget_usd=0, trials_per_scenario=1
        )
    )
    changed = settings.model_copy(
        update={"llm_temperature": 0.4, "eval_simulator_model": "other-buyer"}
    )
    with pytest.raises(ValueError) as exc:
        asyncio.run(resume_benchmark_batch(run.run_id, settings=changed, budget_usd=1))
    assert "temperature" in str(exc.value) and "simulator_model" in str(exc.value)


@pytest.mark.parametrize("existing_store", ["commerce", "checkpoint"])
def test_batch_cannot_migrate_existing_application_databases(
    tmp_path: Path, existing_store: str
) -> None:
    dataset, settings = _fixture(tmp_path)
    path = tmp_path / "control.db"
    if existing_store == "commerce":
        settings = settings.model_copy(update={"db_url": settings.eval_benchmark_db_url})
    else:
        settings = settings.model_copy(update={"checkpoint_db_path": path})
    with pytest.raises(ValueError, match="separate benchmark control database"):
        asyncio.run(run_benchmark_batch(dataset, settings=settings, system_name="shoppilot"))
    assert not path.exists()
