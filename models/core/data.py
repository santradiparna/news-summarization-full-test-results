"""Test data, prediction files and generation settings shared by all eight models.

Prepared data is not in the repository (the datasets have their own licences). Set MDS_DATA to a folder
with <dataset>_test.jsonl.gz files, and newssumm_train.jsonl.gz for training. One JSON object per line:
{"id": ..., "articles": [...], "references": [...]}
"""
from __future__ import annotations

import gzip
import json
import os
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("MDS_DATA", REPO / "data/raw"))
OUTPUT = Path(os.environ.get("MDS_OUTPUT", REPO / "outputs"))
SEED = 42
DATASETS = ["newssumm", "cnn_dailymail", "indosum", "newsroom"]
LABEL = {"newssumm": "NewsSumm", "cnn_dailymail": "CNN/DailyMail", "indosum": "IndoSum", "newsroom": "Newsroom"}
GEN = {"max_new_tokens": 128, "num_beams": 2, "do_sample": False, "early_stopping": True}


def slug(model: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in model).strip("_")


def load_examples(dataset: str, split: str = "test") -> list[dict]:
    with gzip.open(DATA / f"{dataset}_{split}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def sample(dataset: str, n: int) -> list[dict]:
    """The first n test examples in a fixed random order (seed 42). n = 0 means the full test set."""
    path = DATA / f"{dataset}_test.jsonl.gz"
    with gzip.open(path, "rb") as f:  # two passes, so that a small sample never loads the whole file
        total = sum(1 for _ in f)
    order = random.Random(SEED).sample(range(total), total)
    place = {line: i for i, line in enumerate(order[:n] if n else order)}
    rows: list = [None] * len(place)
    with gzip.open(path, "rb") as f:
        for i, line in enumerate(f):
            if i in place:
                rows[place[i]] = json.loads(line)
    return rows


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line cut short by an interruption is generated again
    return rows


def prediction_path(dataset: str, model: str) -> Path:
    path = OUTPUT / dataset / "predictions" / f"{slug(model)}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
