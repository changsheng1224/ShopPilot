from typing import Literal

from alembic.autogenerate.api import AutogenContext

from alembic import context
from shoppilot.config import Settings
from shoppilot.db import models  # noqa: F401 -- register mapped tables on Base.metadata
from shoppilot.db.base import Base, UTCDateTime
from shoppilot.db.session import create_db_engine


def render_item(kind: str, obj: object, autogen_context: AutogenContext) -> str | Literal[False]:
    # Revisions pin the physical type and remain independent of later application models.
    if kind == "type" and isinstance(obj, UTCDateTime):
        return "sa.DateTime(timezone=True)"
    return False


def run_migrations() -> None:
    db_url = context.config.attributes.get("db_url") or Settings().db_url
    if context.is_offline_mode():
        context.configure(url=db_url, target_metadata=Base.metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
        return
    engine = create_db_engine(db_url)
    try:
        with engine.connect() as connection:
            context.configure(
                connection=connection, target_metadata=Base.metadata, render_item=render_item
            )
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


run_migrations()
