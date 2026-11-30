import socket
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from sqlalchemy import URL
from sqlalchemy.orm import Session

from shoppilot.db.migrations import upgrade_head
from shoppilot.db.session import SessionLocal, create_db_engine


@pytest.fixture
def tmp_db_url(tmp_path: Path) -> str:
    return URL.create("sqlite", database=str(tmp_path / "test.db")).render_as_string()


@pytest.fixture
def db_session(tmp_db_url: str) -> Iterator[Session]:
    upgrade_head(tmp_db_url)
    engine = create_db_engine(tmp_db_url)
    try:
        with SessionLocal(bind=engine) as session:
            yield session
    finally:
        engine.dispose()


def _require_loopback(address: object) -> None:
    if isinstance(address, tuple) and address and address[0] in ("127.0.0.1", "::1", "localhost"):
        return
    raise PermissionError(f"Offline tests allow only loopback connections: {address!r}")


type SocketAddress = str | tuple[str, int] | tuple[str, int, int, int]


def _local_connect[R](
    connect: Callable[[socket.socket, SocketAddress], R],
) -> Callable[[socket.socket, SocketAddress], R]:
    def checked(sock: socket.socket, address: SocketAddress) -> R:
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            _require_loopback(address)
        return connect(sock, address)

    return checked


def _local_create_connection[**P](
    connect: Callable[P, socket.socket],
) -> Callable[P, socket.socket]:
    def checked(*args: P.args, **kwargs: P.kwargs) -> socket.socket:
        _require_loopback(args[0] if args else kwargs.get("address"))
        return connect(*args, **kwargs)

    return checked


@pytest.fixture(autouse=True)
def offline_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket.socket, "connect", _local_connect(socket.socket.connect))
    monkeypatch.setattr(socket.socket, "connect_ex", _local_connect(socket.socket.connect_ex))
    monkeypatch.setattr(
        socket, "create_connection", _local_create_connection(socket.create_connection)
    )
