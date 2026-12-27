"""Loads a pretrained checkpoint and writes its predictions. Used by the model files in models/."""
from __future__ import annotations

import argparse
import json
import time

import torch

from core import data as D


def pick_dtype(half_precision_ok: bool) -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16 if half_precision_ok else torch.float32  # some models break in fp16 on older GPUs


def encode_flat(tok, articles: list[str], max_input: int, prefix: str = "") -> dict:
    """All articles joined into one text."""
    ids = tok(prefix + "\n\n".join(articles), truncation=True, max_length=max_input)["input_ids"]
    return {"input_ids": ids, "global": [1] + [0] * (len(ids) - 1)}


def run(name: str, checkpoint: str, encode, *, global_attention: bool = False, half_precision_ok: bool = False,
        select=None, before_batch=None) -> None:
    """encode(tok, articles) -> {"input_ids", "global"}; select(articles) -> the articles to keep."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    p = argparse.ArgumentParser(description=f"Generate summaries with {name} ({checkpoint})")
    p.add_argument("--dataset", choices=D.DATASETS, default="newssumm")
    p.add_argument("--limit", type=int, default=100, help="0 = full test set")
    p.add_argument("--batch", type=int, default=1)
    a = p.parse_args()
    path = D.prediction_path(a.dataset, name)
    done = {r["id"] for r in D.read_jsonl(path)}
    todo = [e for e in D.sample(a.dataset, a.limit) if e["id"] not in done]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).to(device, pick_dtype(half_precision_ok)).eval()
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for n in range(0, len(todo), a.batch):
            part = todo[n:n + a.batch]
            items = [encode(tok, select(e["articles"]) if select else e["articles"]) for e in part]
            width = max(len(i["input_ids"]) for i in items)
            if before_batch:
                before_batch(model, width)

            def pad(rows, value):
                return torch.tensor([r + [value] * (width - len(r)) for r in rows], device=device)
            kw = {"input_ids": pad([i["input_ids"] for i in items], tok.pad_token_id),
                  "attention_mask": pad([[1] * len(i["input_ids"]) for i in items], 0)}
            if global_attention:
                kw["global_attention_mask"] = pad([i["global"] for i in items], 0)
            with torch.inference_mode():
                seq = model.generate(**kw, **D.GEN)
            for e, text in zip(part, tok.batch_decode(seq, skip_special_tokens=True)):
                f.write(json.dumps({"id": e["id"], "prediction": text.strip()}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{a.dataset} {n + len(part)}/{len(todo)} {(time.time() - t0) / (n + len(part)):.1f}s each", flush=True)
