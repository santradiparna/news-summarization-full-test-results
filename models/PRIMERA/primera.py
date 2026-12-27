"""PRIMERA fine-tuned on Multi-News, used as released."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.pretrained import run  # noqa: E402

NAME = "PRIMERA"
CHECKPOINT = "allenai/PRIMERA-multinews"
MAX_INPUT = 4096


def encode(tok, articles):
    """Official input format: an equal share of tokens per document and <doc-sep> after each one."""
    sep = tok.convert_tokens_to_ids("<doc-sep>")
    share = (MAX_INPUT - 2) // len(articles) - 1
    ids = [tok.bos_token_id]
    for a in articles:
        ids += tok(a, add_special_tokens=False, truncation=True, max_length=share)["input_ids"] + [sep]
    ids.append(tok.eos_token_id)
    return {"input_ids": ids, "global": [int(i == 0 or t == sep) for i, t in enumerate(ids)]}


if __name__ == "__main__":
    run(NAME, CHECKPOINT, encode, global_attention=True)
