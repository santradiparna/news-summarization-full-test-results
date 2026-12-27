"""Flan-T5-base with the 'summarize:' instruction, used as released."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.pretrained import encode_flat, run  # noqa: E402

NAME = "T5"
CHECKPOINT = "google/flan-t5-base"
MAX_INPUT = 1024


def encode(tok, articles):
    return encode_flat(tok, articles, MAX_INPUT, prefix="summarize: ")


if __name__ == "__main__":
    run(NAME, CHECKPOINT, encode)
