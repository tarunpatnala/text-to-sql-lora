"""Run every generated query and compare its rows with the rows of the reference query."""

import json
import math
import re
import sys
import time
from collections import defaultdict

import torch

from .config import MERGED, REPORTS, load_config
from .data import Example, load_splits
from .model import SqlWriter
from .sandbox import Sandbox, SqlError, same_result


def wants_order(sql: str) -> bool:
    """True if the outermost query has ORDER BY. One inside brackets does not count."""
    previous = None
    while previous != sql:
        previous, sql = sql, re.sub(r"\([^()]*\)", "", sql)
    return bool(re.search(r"\border\s+by\b", sql, re.IGNORECASE))


def score(example: Example, sql: str) -> str:
    """Return "correct", "wrong" or "invalid"."""
    with Sandbox(example.setup) as db:
        expected = db.query(example.sql)
        try:
            actual = db.query(sql)
        except SqlError:
            return "invalid"
    return "correct" if same_result(expected, actual, wants_order(example.sql)) else "wrong"


def mcnemar(only_a: int, only_b: int) -> float:
    """Chance of a gap this lopsided if both models were equally good (exact, two-sided)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1))
    return min(1.0, float(2 * tail / 2**n))


def run(writer: SqlWriter, examples: list[Example], max_new_tokens: int, size: int = 16):
    """Generate in batches of similar length, then return results in the original order."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].schema))
    queries = [""] * len(examples)
    for start in range(0, len(order), size):
        rows = order[start : start + size]
        batch = [(examples[i].schema, examples[i].question) for i in rows]
        for i, sql in zip(rows, writer.write(batch, max_new_tokens), strict=True):
            queries[i] = sql
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()  # every batch has a new shape; see answer_loss in train.py
    return queries, [score(e, q) for e, q in zip(examples, queries, strict=True)]


def summary(results: list[str]) -> dict:
    n = len(results)
    correct = results.count("correct") / n
    margin = 1.96 * math.sqrt(correct * (1 - correct) / n)
    return {
        "execution_accuracy": round(correct, 4),
        "margin_95": round(margin, 4),
        "valid_sql": round(1 - results.count("invalid") / n, 4),
    }


def main() -> None:
    config = load_config()
    _, _, test = load_splits(config)
    limit = config["generate"]["max_new_tokens"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    base = config["model"]
    writers = {"base": (base["base"], base["revision"]), "tuned": (MERGED, None)}
    queries, results, version = {}, {}, ""
    for name, (source, revision) in writers.items():
        writer = SqlWriter(source, revision, device)
        started = time.time()
        queries[name], results[name] = run(writer, test, limit)
        version = writer.version
        print(name, summary(results[name]), f"{time.time() - started:.0f}s", flush=True)
        del writer

    pairs = list(zip(results["base"], results["tuned"], strict=True))
    by_kind = defaultdict(lambda: {"examples": 0, "base": 0, "tuned": 0})
    for example, (before, after) in zip(test, pairs, strict=True):
        row = by_kind[example.complexity]
        row["examples"] += 1
        row["base"] += before == "correct"
        row["tuned"] += after == "correct"

    metrics = {
        "model_version": version,
        "test_examples": len(test),
        "base": summary(results["base"]),
        "tuned": summary(results["tuned"]),
        "fixed_by_tuning": sum(b != "correct" and t == "correct" for b, t in pairs),
        "broken_by_tuning": sum(b == "correct" and t != "correct" for b, t in pairs),
        "by_complexity": dict(sorted(by_kind.items(), key=lambda kv: -kv[1]["examples"])),
    }
    metrics["p_value"] = mcnemar(metrics["fixed_by_tuning"], metrics["broken_by_tuning"])
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (REPORTS / "predictions.jsonl").open("w") as out:
        for i, e in enumerate(test):
            row = {"schema": e.schema, "question": e.question, "reference": e.sql}
            for name in writers:
                row |= {name: queries[name][i], f"{name}_result": results[name][i]}
            out.write(json.dumps(row) + "\n")
    print(json.dumps(metrics, indent=2))

    gates, tuned = config["gates"], metrics["tuned"]
    gain = tuned["execution_accuracy"] - metrics["base"]["execution_accuracy"]
    if (
        tuned["execution_accuracy"] < gates["min_execution_accuracy"]
        or gain < gates["min_gain_over_base"]
        or tuned["valid_sql"] < gates["min_valid_sql"]
    ):
        sys.exit("quality gates failed")
    print("all quality gates passed")


if __name__ == "__main__":
    main()
