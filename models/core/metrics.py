"""ROUGE-1/2/L, BERTScore, coverage, copying, repetition and the combined reward used in this project."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

WEIGHTS = {"rouge1_f1": 0.30, "rouge2_f1": 0.20, "rougeL_f1": 0.25, "bertscore_f1": 0.15,
           "coverage": 0.10, "copy_rate": -0.05, "repetition": -0.05}


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", text.lower())


def grams4(text: str) -> set:
    t = words(text)
    return {tuple(t[i:i + 4]) for i in range(len(t) - 3)}


def repetition(text: str) -> float:
    s = [x.strip().lower() for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()]
    return sum(c > 1 for c in Counter(s).values()) / len(s) if len(s) > 1 else 0.0


def lexical(scorer, pred: str, refs: list[str], source: str) -> dict:
    """ROUGE from the human summary with the best F1 (a cluster can have several)."""
    scores = [scorer.score(r, pred) for r in refs]
    row = {}
    for m in ("rouge1", "rouge2", "rougeL"):
        b = max((s[m] for s in scores), key=lambda x: x.fmeasure)
        row.update({f"{m}_precision": b.precision, f"{m}_recall": b.recall, f"{m}_f1": b.fmeasure})
    rw, pw, g = set(words(" ".join(refs))), set(words(pred)), grams4(pred)
    row["coverage"] = len(rw & pw) / max(len(rw), 1)
    row["copy_rate"] = len(g & grams4(source)) / len(g) if g else 0.0
    row["repetition"] = repetition(pred)
    row["words"] = len(pred.split())
    return row


def bertscore_f1(preds: list[str], refs: list[list[str]], dataset: str) -> np.ndarray:
    """IndoSum uses a multilingual encoder, so its values cannot be compared with the other datasets."""
    import torch
    from bert_score import BERTScorer
    name, layer, lang = (("bert-base-multilingual-cased", 9, "id") if dataset == "indosum"
                         else ("distilbert-base-uncased", 5, "en"))
    scorer = BERTScorer(model_type=name, num_layers=layer, lang=lang, batch_size=16,
                        device="cuda" if torch.cuda.is_available() else "cpu")
    pairs = [(i, p, r) for i, (p, rs) in enumerate(zip(preds, refs)) if p.strip() for r in rs if r.strip()]
    best = np.zeros(len(preds))
    if pairs:
        f = scorer.score([x[1] for x in pairs], [x[2] for x in pairs])[2].numpy()
        for (i, _, _), v in zip(pairs, f):
            best[i] = max(best[i], v)
    return best


def score(dataset: str, examples: list[dict], preds: list[str]):
    import pandas as pd
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=dataset != "indosum")
    frame = pd.DataFrame([lexical(scorer, p, e["references"], "\n\n".join(e["articles"])) for p, e in zip(preds, examples)])
    frame["bertscore_f1"] = bertscore_f1(preds, [e["references"] for e in examples], dataset)
    frame["reward"] = sum(w * frame[k] for k, w in WEIGHTS.items())
    frame.insert(0, "id", [str(e["id"]) for e in examples])
    return frame
