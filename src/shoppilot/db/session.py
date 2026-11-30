import sqlite3
from collections.abc import Iterator

from fastapi import Request
from sqlalchemy import Engine, create_engine, event, make_url
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import ConnectionPoolEntry


def _configure_sqlite(connection: sqlite3.Connection, record: ConnectionPoolEntry) -> None:
    # These pragmas must run outside the driver's transaction.
    connection.autocommit = True
    try:
        cursor = connection.cursor()
        try:
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
        finally:
            cursor.close()
    finally:
        connection.autocommit = False


def create_db_engine(db_url: str, *, echo: bool = False) -> Engine:
    engine = create_engine(db_url, echo=echo)
    if make_url(db_url).get_backend_name() == "sqlite":
        event.listen(engine, "connect", _configure_sqlite)
    return engine


SessionLocal = sessionmaker(expire_on_commit=False)


def get_db_session(request: Request) -> Iterator[Session]:
    with SessionLocal(bind=request.app.state.db_engine) as session:
        yield session
