"""Lifetime of the independent SQLite checkpoint store."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver


@contextmanager
def open_checkpointer(path: Path) -> Iterator[SqliteSaver]:
    path.parent.mkdir(parents=True, exist_ok=True)
    # from_conn_string closes the connection and permits the graph's worker threads.
    with SqliteSaver.from_conn_string(str(path)) as saver:
        yield saver
