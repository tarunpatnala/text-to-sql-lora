"""Keep only examples whose answer can be checked by running it, then split by schema."""

import re
from dataclasses import dataclass

import pandas as pd
from huggingface_hub import hf_hub_download

from .sandbox import Sandbox, SqlError

# Answers that depend on today's date or on chance cannot be scored twice the same way.
_UNSTABLE = re.compile(r"\b(now|current_date|current_time|current_timestamp|random)\b", re.I)


@dataclass(frozen=True)
class Example:
    schema: str  # what the model sees
    question: str
    sql: str
    setup: str  # tables plus rows; used for scoring and never shown to the model
    complexity: str


def is_answerable(sql: str, question: str, schema: str) -> bool:
    """False if the query uses a value that the question and schema never mention.

    Without this, "shipped from Tokyo" can have the answer `warehouse_id = 3`, which
    teaches a model to make values up. Dates only need their year to be mentioned.
    """
    known = f"{question} {schema}".casefold()
    for text in re.findall(r"'((?:[^']|'')*)'", sql):
        value = text.replace("''", "'").strip("% ").casefold()
        if re.match(r"\d{4}-\d{2}", value):
            value = value[:4]
        if value not in known:
            return False
    ids = re.findall(r"=\s*(\d+)\b", sql)
    return all(n in question or int(n) <= 1 for n in ids)


def to_example(row) -> Example | None:
    sql = row.sql.strip().rstrip(";").strip()
    if not re.match(r"(select|with)\b", sql, re.I) or _UNSTABLE.search(sql):
        return None
    try:
        with Sandbox(row.sql_context) as db:
            rows, schema = db.query(sql), db.schema()
    except SqlError:
        return None
    # An empty result matches any other query that finds nothing, so it proves little.
    if not any(value is not None for r in rows for value in r):
        return None
    question = " ".join(row.sql_prompt.split())
    if not is_answerable(sql, question, schema):
        return None
    return Example(schema, question, sql, row.sql_context, row.sql_complexity)


def usable(frame: pd.DataFrame) -> list[Example]:
    return [e for row in frame.itertuples() if (e := to_example(row))]


def schema_key(schema: str) -> str:
    return " ".join(schema.casefold().split())


def split(
    train: list[Example], test: list[Example], n_train: int, n_val: int, n_test: int
) -> tuple[list[Example], list[Example], list[Example]]:
    """Every schema ends up in exactly one split. Inputs must already be shuffled."""
    test = test[:n_test]
    seen_in_test = {schema_key(e.schema) for e in test}
    pool = [e for e in train if schema_key(e.schema) not in seen_in_test]
    val = pool[:n_val]
    seen_in_val = {schema_key(e.schema) for e in val}
    fit = [e for e in pool[n_val:] if schema_key(e.schema) not in seen_in_val][:n_train]
    return fit, val, test


def load_splits(config: dict) -> tuple[list[Example], list[Example], list[Example]]:
    data, seed = config["data"], config["train"]["seed"]

    def read(name: str) -> pd.DataFrame:
        path = hf_hub_download(
            data["repo"],
            f"synthetic_text_to_sql_{name}.snappy.parquet",
            repo_type="dataset",
            revision=data["revision"],
        )
        return pd.read_parquet(path).sample(frac=1, random_state=seed)

    return split(
        usable(read("train")),
        usable(read("test")),
        data["train_examples"],
        data["val_examples"],
        data["test_examples"],
    )
