"""Record real weights, predictions and scores for explainer.html."""

import json

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from text_to_sql.config import ADAPTER, REPORTS, ROOT, load_config
from text_to_sql.data import load_splits
from text_to_sql.sandbox import Sandbox

LAYER = "model.layers.14.self_attn.v_proj"
SIZE = 24  # a corner of the matrix, small enough to draw


def corner(matrix: torch.Tensor) -> list[list[float]]:
    """Absolute values of the top-left corner, scaled so the largest is 1."""
    part = matrix[:SIZE, :SIZE].abs()
    return [[round(v, 3) for v in row] for row in (part / part.max()).tolist()]


def pick_example(config: dict) -> dict:
    """The first short test question that the base model got wrong and the tuned one got right."""
    tests = {(e.schema, e.question): e for e in load_splits(config)[2]}
    for line in (REPORTS / "predictions.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["base_result"] != "wrong" or row["tuned_result"] != "correct":
            continue
        with Sandbox(tests[row["schema"], row["question"]].setup) as db:
            base, tuned = db.query(row["base"]), db.query(row["tuned"])
        if len(row["schema"]) < 130 and 1 <= len(base) <= 4 and len(tuned) <= 4:
            keep = ("schema", "question", "base", "tuned")
            return {k: row[k] for k in keep} | {"base_rows": base, "tuned_rows": tuned}
    raise SystemExit("no suitable example")


def main() -> None:
    config = load_config()
    base, lora = config["model"], config["lora"]
    path = hf_hub_download(base["base"], "model.safetensors", revision=base["revision"])
    with safe_open(path, "pt") as f:
        weight = f.get_tensor(f"{LAYER}.weight").float()
    with safe_open(ADAPTER / "adapter_model.safetensors", "pt") as f:
        prefix = f"base_model.model.{LAYER}"
        down = f.get_tensor(f"{prefix}.lora_A.weight").float()
        up = f.get_tensor(f"{prefix}.lora_B.weight").float()
    change = lora["alpha"] / lora["rank"] * up @ down

    training = json.loads((REPORTS / "training.json").read_text())
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    trace = {
        "shape": list(weight.shape),
        "rank": lora["rank"],
        "weight": corner(weight),
        "change": corner(change),
        "merged": corner(weight + change),
        "relative_size": round((change.norm() / weight.norm()).item(), 4),
        "trainable": training["trainable"],
        "total": training["total"],
        "minutes": round(training["seconds"] / 60),
        "history": training["history"],
        "example": pick_example(config),
        "metrics": {k: metrics[k] for k in ("test_examples", "base", "tuned")},
    }
    (ROOT / "docs" / "trace.js").write_text(f"const TRACE = {json.dumps(trace)};\n")


if __name__ == "__main__":
    main()
