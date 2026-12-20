from types import SimpleNamespace

import pytest

from text_to_sql.data import Example, is_answerable, split, to_example
from text_to_sql.prompt import extract_sql


def row(sql: str, context: str = "CREATE TABLE t (a INT); INSERT INTO t VALUES (1), (2);"):
    return SimpleNamespace(
        sql=sql, sql_context=context, sql_prompt=" How  many? ", sql_complexity="basic SQL"
    )


def test_keeps_a_query_that_runs():
    example = to_example(row("SELECT COUNT(*) FROM t;"))
    assert example.schema == "CREATE TABLE t (a INT);"
    assert (example.sql, example.question) == ("SELECT COUNT(*) FROM t", "How many?")


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM t",
        "SELECT b FROM t",
        "SELECT a FROM t WHERE a > 9",
        "SELECT MAX(a) FROM t WHERE a > 9",
        "SELECT DATE('now')",
        "SELECT a FROM t ORDER BY RANDOM()",
    ],
)
def test_drops_what_cannot_be_scored(sql):
    assert to_example(row(sql)) is None


@pytest.mark.parametrize(
    ("question", "sql", "expected"),
    [
        ("Orders from Tokyo?", "SELECT * FROM t WHERE city = 'Tokyo'", True),
        ("Orders from Tokyo?", "SELECT * FROM t WHERE warehouse_id = 3", False),
        ("Orders from Texas?", "SELECT * FROM t WHERE state = 'TX'", False),
        ("Names with 'ann'?", "SELECT * FROM t WHERE name LIKE '%Ann%'", True),
        ("Sales in 2021?", "SELECT * FROM t WHERE day >= '2021-01-01'", True),
        ("Active users?", "SELECT * FROM t WHERE active = 1", True),
    ],
)
def test_answers_must_be_knowable(question, sql, expected):
    assert is_answerable(sql, question, "CREATE TABLE t (city TEXT);") is expected


def test_no_schema_is_in_two_splits():
    def make(i: int, case=str.lower) -> Example:
        return Example(case(f"create table t{i % 40} (a int);"), "q", "select 1", "", "basic SQL")

    train, val, test = split(
        [make(i) for i in range(400)], [make(i, str.upper) for i in range(10)], 200, 20, 10
    )
    keys = [{e.schema.casefold() for e in part} for part in (train, val, test)]
    assert all(keys) and sum(map(len, keys)) == len(set.union(*keys))


@pytest.mark.parametrize(
    "text",
    ["SELECT 1;", "```sql\nSELECT 1;\n```", "Sure:\n```\nSELECT 1\n```\nDone", "```sql\nSELECT 1"],
)
def test_extract_sql(text):
    assert extract_sql(text) == "SELECT 1"
