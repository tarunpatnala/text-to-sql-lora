"""Run or check SQL safely in a throwaway in-memory SQLite database.

Generated SQL is untrusted, and so are schemas sent to the API. SQLite asks the authorizer
about every action a statement would take, which is stronger than searching the text for
words like DROP.
"""

import math
import re
import sqlite3
import time
from collections import Counter

_READ = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
_SCHEMA = _READ | {
    sqlite3.SQLITE_CREATE_TABLE,
    sqlite3.SQLITE_CREATE_INDEX,  # made implicitly by PRIMARY KEY and UNIQUE
    sqlite3.SQLITE_INSERT,
    sqlite3.SQLITE_UPDATE,  # SQLite updates its own catalogue when it creates a table
    sqlite3.SQLITE_REINDEX,
    sqlite3.SQLITE_TRANSACTION,
}
MAX_ROWS = 1000


class SqlError(Exception):
    """The SQL was invalid, not allowed, or too slow."""


class Sandbox:
    def __init__(self, setup: str, timeout: float = 1.0):
        """`setup` may create tables and insert rows, and nothing else."""
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute("PRAGMA max_page_count = 4096")  # 16 MB, so rows cannot fill memory
        self._db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        self._db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
        self._timeout = timeout
        try:
            self._guarded(_SCHEMA, lambda: self._db.executescript(setup))
        except SqlError:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        self._db.close()

    def schema(self) -> str:
        """The CREATE TABLE statements, without any of the rows."""
        rows = self._guarded(
            _READ,
            lambda: self._db.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL"
            ).fetchall(),
        )
        return "\n".join(f"{' '.join(sql.split())};" for (sql,) in rows)

    def query(self, sql: str) -> list[tuple]:
        """Run one read-only statement."""
        _require_query(sql)
        return self._guarded(_READ, lambda: self._db.execute(sql).fetchmany(MAX_ROWS))

    def check(self, sql: str) -> None:
        """Raise SqlError unless this is one valid read-only query. Does not run it."""
        _require_query(sql)
        self._guarded(_READ, lambda: self._db.execute(f"EXPLAIN {sql}").fetchall())

    def _guarded(self, allowed: set[int], action):
        deadline = time.monotonic() + self._timeout

        def authorize(code, *_):
            return sqlite3.SQLITE_OK if code in allowed else sqlite3.SQLITE_DENY

        self._db.set_authorizer(authorize)
        self._db.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        try:
            return action()
        except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as error:
            raise SqlError(str(error)) from error


def _require_query(sql: str) -> None:
    """The authorizer is never asked about an empty statement, so check the first word too."""
    if not re.match(r"\s*(select|with|values)\b", sql, re.IGNORECASE):
        raise SqlError("not a SELECT query")


def same_result(a: list[tuple], b: list[tuple], ordered: bool) -> bool:
    """Compare rows by value. Column names are ignored; row order counts only if asked for."""

    def normal(value):
        if isinstance(value, (int, float)):
            return float(f"{value:.6g}") if math.isfinite(value) else str(value)
        return value

    left, right = ([tuple(map(normal, row)) for row in rows] for rows in (a, b))
    return left == right if ordered else Counter(left) == Counter(right)
