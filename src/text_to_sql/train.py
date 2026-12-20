"""Fine-tune with LoRA: the base model stays frozen and small add-on matrices learn."""

import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ADAPTER, REPORTS, load_config
from .data import Example, load_splits
from .prompt import build_prompt

IGNORE = -100


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def encode(tokenizer, example: Example) -> tuple[list[int], list[int]]:
    """Token ids and targets. The prompt is ignored, so only the SQL is graded."""
    prompt = tokenizer(build_prompt(tokenizer, example.schema, example.question)).input_ids
    answer = [*tokenizer(example.sql).input_ids, tokenizer.eos_token_id]
    return prompt + answer, [IGNORE] * len(prompt) + answer


def collate(rows: list[tuple[list[int], list[int]]], pad: int) -> tuple[torch.Tensor, ...]:
    """Pad on the right to a multiple of 32, so the GPU sees few different shapes."""
    width = 32 * math.ceil(max(len(ids) for ids, _ in rows) / 32)
    ids = torch.tensor([i + [pad] * (width - len(i)) for i, _ in rows])
    labels = torch.tensor([t + [IGNORE] * (width - len(t)) for _, t in rows])
    mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in rows])
    return ids, labels, mask


def answer_loss(model, ids, labels, mask) -> tuple[torch.Tensor, int]:
    """Summed loss over the SQL tokens, and how many there were.

    The vocabulary has 151,936 entries, so scoring only the positions that count
    saves a lot of memory. Their number is rounded up to a multiple of 64 with ignored
    rows: on Apple GPUs every new shape keeps its own cached memory, and thousands of
    slightly different shapes would fill the machine.
    """
    base = model.get_base_model()
    hidden = base.model(input_ids=ids, attention_mask=mask).last_hidden_state
    targets = labels[:, 1:]
    graded = targets != IGNORE
    rows, wanted = hidden[:, :-1][graded], targets[graded]
    extra = -len(rows) % 64
    rows = torch.cat([rows, rows.new_zeros(extra, rows.size(1))])
    wanted = torch.cat([wanted, wanted.new_full((extra,), IGNORE)])
    scores = base.lm_head(rows).float()
    return cross_entropy(scores, wanted, reduction="sum"), int(graded.sum())


def memory_gb(device: str) -> float:
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    return torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0


def make_batches(rows: list, size: int, rng: random.Random) -> list[list]:
    """Shuffle, then group rows of similar length so little padding is needed."""
    rows = rng.sample(rows, len(rows))
    chunk = size * 50
    batches = []
    for start in range(0, len(rows), chunk):
        near = sorted(rows[start : start + chunk], key=lambda r: len(r[0]))
        batches += [near[i : i + size] for i in range(0, len(near), size)]
    rng.shuffle(batches)
    return batches


def schedule(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


@torch.no_grad()
def evaluate_loss(model, rows, size, pad, device) -> float:
    model.eval()
    total, tokens = 0.0, 0
    for start in range(0, len(rows), size):
        batch = [t.to(device) for t in collate(rows[start : start + size], pad)]
        loss, count = answer_loss(model, *batch)
        total, tokens = total + loss.item(), tokens + count
    model.train()
    return total / tokens


def main() -> None:
    config = load_config()
    cfg, base = config["train"], config["model"]
    device = pick_device()
    torch.manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])  # noqa: S311 - shuffling, not security

    tokenizer = AutoTokenizer.from_pretrained(base["base"], revision=base["revision"])
    model = AutoModelForCausalLM.from_pretrained(
        base["base"], revision=base["revision"], dtype=torch.bfloat16
    )
    lora = config["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=lora["rank"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"],
        ),
    ).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    trained, total = sum(p.numel() for p in trainable), sum(p.numel() for p in model.parameters())
    print(f"{device}: training {trained:,} of {total:,} numbers ({trained / total:.1%})")

    train, val, _ = load_splits(config)
    limit = config["data"]["max_tokens"]
    train_rows = [r for e in train if len((r := encode(tokenizer, e))[0]) <= limit]
    val_rows = [r for e in val if len((r := encode(tokenizer, e))[0]) <= limit]
    pad, size, group = tokenizer.pad_token_id, cfg["batch_size"], cfg["gradient_accumulation"]

    steps = cfg["epochs"] * math.ceil(math.ceil(len(train_rows) / size) / group)
    optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"], weight_decay=0.0)
    warmup = max(1, int(steps * cfg["warmup_fraction"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: schedule(s, steps, warmup))

    best = evaluate_loss(model, val_rows, size, pad, device)
    history, started = [{"step": 0, "val": round(best, 4)}], time.time()
    print(f"{len(train_rows)} examples, {steps} steps, validation loss before: {best:.3f}")
    step, running, seen = 0, 0.0, 0
    every = max(1, steps // 10)
    for _ in range(cfg["epochs"]):
        batches = make_batches(train_rows, size, rng)
        for start in range(0, len(batches), group):
            parts = [collate(b, pad) for b in batches[start : start + group]]
            answers = sum(int((labels[:, 1:] != IGNORE).sum()) for _, labels, _ in parts)
            for part in parts:
                loss, _ = answer_loss(model, *(t.to(device) for t in part))
                (loss / answers).backward()  # the mean over every SQL token in the group
                running += loss.item()
            if not math.isfinite(running):
                raise RuntimeError(f"loss became {running} at step {step}")
            seen += answers
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            if device == "mps" and step % 10 == 0:
                torch.mps.empty_cache()

            if step % every == 0 or step == steps:
                val_loss = evaluate_loss(model, val_rows, size, pad, device)
                row = {"step": step, "train": round(running / seen, 4), "val": round(val_loss, 4)}
                history.append(row)
                running, seen = 0.0, 0
                print(
                    f"{row}  {time.time() - started:.0f}s  {memory_gb(device):.1f} GB", flush=True
                )
                if val_loss < best:
                    best = val_loss
                    model.save_pretrained(ADAPTER)

    REPORTS.mkdir(exist_ok=True)
    report = {
        "device": device,
        "seconds": round(time.time() - started),
        "trainable": trained,
        "total": total,
        "history": history,
    }
    (REPORTS / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
