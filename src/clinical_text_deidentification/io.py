"""Paths and small file helpers."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
SEED = 13
SIZES = {"train": 3000, "dev": 500, "test": 1000}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def write_json(name: str, obj: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def notes(split: str) -> list[dict]:
    return read_jsonl(DATA / f"notes_{split}.jsonl")


def train_pools() -> dict:
    return json.loads((DATA / "pools_train.json").read_text())
