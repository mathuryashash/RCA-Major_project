"""What was done, to what, and whether it helped."""

import sqlite3
import time

from telemetry import config, store

_COLUMNS = ("id", "ts", "resource", "program", "action", "automatic", "cause",
            "value_before", "value_after", "result", "undo", "undone_ts")


def _connect() -> sqlite3.Connection:
    connection = store.connect(config.db_path())
    store.init_schema(connection)
    return connection


def _run(sql: str, values=()) -> tuple[list, int]:
    connection = _connect()
    try:
        cursor = connection.execute(sql, values)
        return cursor.fetchall(), cursor.lastrowid
    finally:
        connection.close()


def record(resource: str, program: str, action: str, *, automatic: bool = False, cause: str = "",
           before: float | None = None, result: str = "", undo: str = "") -> int:
    return _run(
        "INSERT INTO fixes (ts, resource, program, action, automatic, cause, value_before, result, undo) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (int(time.time()), resource, program, action, int(automatic), cause, before, result, undo))[1]


def finish(row: int, after: float | None, result: str) -> None:
    _run("UPDATE fixes SET value_after = ?, result = ? WHERE id = ?", (after, result, row))


def mark_undone(row: int) -> None:
    _run("UPDATE fixes SET undone_ts = ? WHERE id = ?", (int(time.time()), row))


def recent(limit: int = 50) -> list[dict]:
    rows, _ = _run(f"SELECT {', '.join(_COLUMNS)} FROM fixes ORDER BY id DESC LIMIT ?", (limit,))
    return [dict(zip(_COLUMNS, row)) for row in rows]


def automatic_not_undone() -> list[dict]:
    return [row for row in recent(500) if row["automatic"] and row["undo"] and not row["undone_ts"]]


def track_record() -> dict[tuple[str, str], tuple[int, int]]:
    """(program, resource) -> times stopping it helped, times it was checked."""
    rows, _ = _run(
        "SELECT program, resource, SUM(result IN ('fixed', 'helped')), COUNT(*) FROM fixes "
        "WHERE result IN ('fixed', 'helped', 'no change') GROUP BY program, resource")
    return {(program, resource): (helped, checked) for program, resource, helped, checked in rows}
