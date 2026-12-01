"""Load a reproducible commerce scenario into a migrated database."""

import argparse
import json
from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum
from importlib.resources import files
from pathlib import Path

import yaml
from sqlalchemy.orm import Session

from shoppilot.config import Settings, require_resettable_env
from shoppilot.contracts.common import ReadModel
from shoppilot.db.migrations import upgrade_head
from shoppilot.db.models import Base
from shoppilot.db.seed_schema import BusinessSeedFile
from shoppilot.db.session import SessionLocal, create_db_engine
from shoppilot.db.snapshot import compute_db_state_hash, export_db_snapshot

type SeedSource = str | Path | Mapping[str, object] | BusinessSeedFile


class SeedLoadResult(ReadModel):
    row_counts: dict[str, int]
    anchor_time: datetime
    db_state_hash: str


def _load_seed(source: SeedSource) -> BusinessSeedFile:
    if isinstance(source, (Path, str)):
        path = Path(source)
        with path.open(encoding="utf-8-sig") as stream:
            if path.suffix.lower() == ".json":
                return BusinessSeedFile.model_validate(json.load(stream))
            if path.suffix.lower() in {".yaml", ".yml"}:
                return BusinessSeedFile.model_validate(yaml.safe_load(stream))
        raise ValueError(f"Unsupported seed file type: {path.suffix}")
    if isinstance(source, BusinessSeedFile):
        return source
    return BusinessSeedFile.model_validate(source)


def reset_and_load_seed(
    session: Session,
    seed_path_or_data: SeedSource,
    settings: Settings,
) -> SeedLoadResult:
    require_resettable_env(settings)
    seed = _load_seed(seed_path_or_data)
    rows = seed.database_rows()
    rows["idempotency_records"] = []
    # Delete every mapped table, including operational rows the seed file does not list.
    # Seed order is parents first; deletion must be the reverse so foreign keys hold.
    tables = list(Base.metadata.sorted_tables)
    try:
        session.flush()
        connection = session.connection()
        for table in reversed(tables):
            connection.execute(table.delete())
        for table in tables:
            records = rows.get(table.name, [])
            if records:
                connection.execute(table.insert(), records)
        result = SeedLoadResult(
            row_counts={name: len(records) for name, records in rows.items()},
            anchor_time=seed.anchor_time,
            db_state_hash=compute_db_state_hash(export_db_snapshot(session)),
        )
        session.commit()
    except BaseException:
        session.rollback()
        raise
    session.expire_all()
    return result


class BuiltinSeed(StrEnum):
    MULTI_ORDER = "multi_order_cases.yaml"
    MULTI_AGENT = "multi_agent_cases.yaml"
    DEMO = "demo_base.yaml"
    POLICY_PRICING = "policy_pricing_cases.yaml"
    HANDOFF_LIFECYCLE = "handoff_lifecycle_cases.yaml"


def builtin_seed_path(seed: BuiltinSeed) -> Path:
    packaged = files("shoppilot").joinpath("seeds", seed.value)
    if isinstance(packaged, Path) and packaged.is_file():
        return packaged
    # Poetry editable installs keep the seed at the project root.
    return Path(__file__).resolve().parents[3] / "seeds" / seed.value


def demo_seed_path() -> Path:
    return builtin_seed_path(BuiltinSeed.DEMO)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reset the local ShopPilot scenario database.")
    parser.add_argument(
        "seed", type=Path, nargs="?", help="YAML or JSON seed (default: demo_base.yaml)"
    )
    args = parser.parse_args()
    settings = Settings()
    require_resettable_env(settings)
    seed = _load_seed(args.seed or demo_seed_path())
    upgrade_head(settings.db_url)
    engine = create_db_engine(settings.db_url, echo=settings.echo_sql)
    try:
        with SessionLocal(bind=engine) as session:
            print(reset_and_load_seed(session, seed, settings).model_dump_json())
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
