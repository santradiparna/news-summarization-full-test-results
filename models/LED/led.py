"""LED (Longformer encoder-decoder), used as released."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.pretrained import encode_flat, run  # noqa: E402

NAME = "LED"
CHECKPOINT = "allenai/led-base-16384"
MAX_INPUT = 4096


def encode(tok, articles):
    return encode_flat(tok, articles, MAX_INPUT)


if __name__ == "__main__":
    run(NAME, CHECKPOINT, encode, global_attention=True, half_precision_ok=True)
