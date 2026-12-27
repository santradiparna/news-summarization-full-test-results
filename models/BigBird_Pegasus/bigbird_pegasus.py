"""BigBird-Pegasus fine-tuned on arXiv papers, used as released."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.pretrained import encode_flat, run  # noqa: E402

NAME = "BigBird-Pegasus"
CHECKPOINT = "google/bigbird-pegasus-large-arxiv"
MAX_INPUT = 4096


def encode(tok, articles):
    return encode_flat(tok, articles, MAX_INPUT)


def restore_sparse_attention(model, width):
    """The encoder switches itself to full attention on a short input and never switches back."""
    enc = model.get_encoder()
    if getattr(enc, "attention_type", None) == "original_full" and width > 1024:
        enc.set_attention_type("block_sparse")


if __name__ == "__main__":
    run(NAME, CHECKPOINT, encode, before_batch=restore_sparse_attention)
