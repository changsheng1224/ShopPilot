"""Lifetime of the independent SQLite checkpoint store."""

from _thread import LockType
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from weakref import WeakValueDictionary

from langgraph.checkpoint.sqlite import SqliteSaver

# Waiters keep a strong reference until they leave, so idle session IDs need no cleanup.
_session_locks: WeakValueDictionary[str, LockType] = WeakValueDictionary()
_registry_lock = Lock()


def session_turn_lock(session_id: str) -> LockType:
    with _registry_lock:
        lock = _session_locks.get(session_id)
        if lock is None:
            lock = Lock()
            _session_locks[session_id] = lock
        return lock


@contextmanager
def open_checkpointer(path: Path) -> Iterator[SqliteSaver]:
    path.parent.mkdir(parents=True, exist_ok=True)
    # from_conn_string closes the connection and permits the graph's worker threads.
    with SqliteSaver.from_conn_string(str(path)) as saver:
        yield saver
