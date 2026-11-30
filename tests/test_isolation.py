import socket
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from shoppilot.db.models import Order, User
from shoppilot.db.session import create_db_engine


@pytest.fixture
def removable_db(tmp_db_url: str) -> Iterator[None]:
    path = make_url(tmp_db_url).database
    assert path is not None
    yield
    # On Windows unlink also checks that session teardown released the database handle.
    Path(path).unlink()


@pytest.mark.parametrize("marker", ["first", "second"])
def test_same_record_is_isolated_between_cases(
    marker: str, removable_db: None, db_session: Session, tmp_db_url: str
) -> None:
    db_session.add(User(user_id="buyer", name="Buyer", vip_level="standard"))
    db_session.flush()
    db_session.add(
        Order(
            order_id="order-1",
            user_id="buyer",
            shop_id="shop",
            paid_cents=100,
            shipping_cents=0,
            shipping_address=marker,
            status="PAID",
        )
    )
    db_session.commit()

    reader = create_db_engine(tmp_db_url)
    try:
        with Session(reader) as independent:
            assert (
                independent.scalars(
                    select(Order.shipping_address).where(Order.order_id == "order-1")
                ).one()
                == marker
            )
    finally:
        reader.dispose()


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_connections_are_allowed(host: str) -> None:
    family = socket.AF_INET6 if host == "::1" else socket.AF_INET
    with socket.socket(family) as server:
        server.bind((host, 0))
        server.listen()
        with socket.create_connection(address=(host, server.getsockname()[1]), timeout=2) as client:
            peer, _ = server.accept()
            with peer:
                client.sendall(b"ok")
                assert peer.recv(2) == b"ok"


def test_remote_hostname_blocked_before_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_resolution(*args: object, **kwargs: object) -> None:
        pytest.fail("Remote name reached the resolver")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected_resolution)
    with pytest.raises(PermissionError, match="loopback"):
        socket.create_connection(("example.invalid", 443))


def test_direct_remote_connections_are_blocked() -> None:
    with socket.socket() as client:
        with pytest.raises(PermissionError, match="loopback"):
            client.connect(("192.0.2.1", 443))
        with pytest.raises(PermissionError, match="loopback"):
            client.connect_ex(("192.0.2.1", 443))
