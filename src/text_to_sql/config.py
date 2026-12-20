"""Settings come from config.toml, so a run is described by one file."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
ADAPTER = ARTIFACTS / "adapter"
MERGED = ARTIFACTS / "merged"
REPORTS = ROOT / "reports"


def load_config() -> dict:
    return tomllib.loads((ROOT / "config.toml").read_text())
