"""Fold the LoRA matrices into the base weights, so serving needs no extra library.

Each adapted layer becomes W + (alpha / rank) * B @ A. Same answers, plain model.
"""

import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ADAPTER, MERGED, load_config
from .model import sha256


def main() -> None:
    base = load_config()["model"]
    # Merge at full precision, then store at half, so rounding happens only once.
    model = AutoModelForCausalLM.from_pretrained(
        base["base"], revision=base["revision"], dtype=torch.float32
    )
    merged = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().to(torch.bfloat16)
    merged.save_pretrained(MERGED)
    AutoTokenizer.from_pretrained(base["base"], revision=base["revision"]).save_pretrained(MERGED)
    files = sorted(p.name for p in MERGED.iterdir() if p.suffix in {".safetensors", ".json"})
    sums = {name: sha256(MERGED / name) for name in files if name != "manifest.json"}
    (MERGED / "manifest.json").write_text(
        json.dumps({"base": base, "sha256": sums}, indent=2) + "\n"
    )
    print(f"merged model written, version {sums['model.safetensors'][:12]}")


if __name__ == "__main__":
    main()
