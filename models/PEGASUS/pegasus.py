"""PEGASUS fine-tuned on Multi-News, used as released."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.pretrained import encode_flat, run  # noqa: E402

NAME = "PEGASUS"
CHECKPOINT = "google/pegasus-multi_news"
MAX_INPUT = 1024


def encode(tok, articles):
    return encode_flat(tok, articles, MAX_INPUT)


if __name__ == "__main__":
    run(NAME, CHECKPOINT, encode)
