"""Load the model and write SQL with it. Used by evaluation and by the server."""

import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .prompt import build_prompt, extract_sql


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class SqlWriter:
    def __init__(self, source: str | Path, revision: str | None = None, device: str = "cpu"):
        self.version = "base"
        local = Path(source)
        if (local / "manifest.json").exists():
            sums = json.loads((local / "manifest.json").read_text())["sha256"]
            for name, expected in sums.items():
                if sha256(local / name) != expected:
                    raise ValueError(f"{name} does not match its checksum in manifest.json")
            self.version = sums["model.safetensors"][:12]

        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
        self.tokenizer.padding_side = "left"  # so every prompt ends where writing begins
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(source, revision=revision, dtype=dtype)
        self.model.to(device).eval()

    def count_tokens(self, schema: str, question: str) -> int:
        return len(self.tokenizer(build_prompt(self.tokenizer, schema, question)).input_ids)

    @torch.inference_mode()
    def write(
        self,
        requests: list[tuple[str, str]],
        max_new_tokens: int = 256,
        max_seconds: float | None = None,
    ) -> list[str]:
        """One query per (schema, question). Always picks the likeliest token."""
        prompts = [build_prompt(self.tokenizer, s, q) for s, q in requests]
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        config = GenerationConfig(
            do_sample=False,
            max_new_tokens=max_new_tokens,
            max_time=max_seconds,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        output = self.model.generate(**inputs, generation_config=config)
        new = output[:, inputs.input_ids.size(1) :]
        texts = self.tokenizer.batch_decode(new, skip_special_tokens=True)
        return [extract_sql(t) for t in texts]
