import time

import pytest

from text_to_sql.sandbox import Sandbox, SqlError, same_result

SETUP = """
CREATE TABLE pets (id INTEGER PRIMARY KEY, name TEXT UNIQUE, age INT);
INSERT INTO pets VALUES (1, 'Rex', 3), (2, 'Tom', 5);
"""


@pytest.fixture
def db():
    with Sandbox(SETUP) as sandbox:
        yield sandbox


def test_reads_work(db):
    assert db.query("SELECT name FROM pets WHERE age > 4") == [("Tom",)]
    assert db.query("WITH old AS (SELECT * FROM pets) SELECT COUNT(*) FROM old") == [(2,)]
    db.check("SELECT name, RANK() OVER (ORDER BY age) FROM pets")


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE pets",
        "DELETE FROM pets",
        "UPDATE pets SET age = 0",
        "INSERT INTO pets VALUES (3, 'x', 1)",
        "CREATE TABLE t (a INT)",
        "ATTACH DATABASE '/tmp/x.db' AS x",
        "PRAGMA table_info(pets)",
        "SELECT 1; DROP TABLE pets",
        "WITH a AS (SELECT 1) DELETE FROM pets",
        "SELECT nothing FROM pets",
        "SELECT name FROM",
        "",
        "QUERY PLAN SELECT 1",
        "-- just a comment",
    ],
)
def test_everything_else_is_refused(db, sql):
    for action in (db.query, db.check):
        with pytest.raises(SqlError):
            action(sql)
    assert db.query("SELECT COUNT(*) FROM pets") == [(2,)]


def test_endless_query_is_stopped():
    forever = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT MAX(i) FROM n"
    with Sandbox(SETUP, timeout=0.2) as db:
        start = time.monotonic()
        with pytest.raises(SqlError, match="interrupted"):
            db.query(forever)
        assert time.monotonic() - start < 2


def test_setup_cannot_fill_memory():
    bomb = """CREATE TABLE t (a);
    INSERT INTO t WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 3000)
    SELECT zeroblob(900000) FROM n;"""
    with pytest.raises(SqlError, match="full"):
        Sandbox(bomb, timeout=30)


@pytest.mark.parametrize(
    "setup", ["ATTACH DATABASE '/tmp/x.db' AS x;", "CREATE TABLE t (", "PRAGMA writable_schema=1;"]
)
def test_unsafe_setup_is_refused(setup):
    with pytest.raises(SqlError):
        Sandbox(setup)


def test_schema_has_tables_but_no_rows(db):
    assert "CREATE TABLE pets" in db.schema() and "Rex" not in db.schema()


def test_same_result():
    a, b = [(1, "x"), (2, "y")], [(2, "y"), (1.0, "x")]
    assert same_result(a, b, ordered=False) and not same_result(a, b, ordered=True)
    assert same_result([(0.1 + 0.2,)], [(0.3,)], ordered=True)
    assert not same_result([(1,)], [(1,), (1,)], ordered=False)
    assert not same_result([("1",)], [(1,)], ordered=False)
