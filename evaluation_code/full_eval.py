"""Full test-split evaluation of 7 summarisers on 4 datasets.

Stages (each one resumes or skips finished work):
  prepare      raw datasets            -> Prepared/<dataset>_test.jsonl.gz (+ NewsSumm train)
  sage-train   NewsSumm train clusters -> Models/SAGE_MDS_RL/policy.npz
  benchmark    time a small sample on the GPU and check half precision against fp32
  generate     Prepared + checkpoint   -> Predictions/<dataset>/<model>.jsonl
  score        Predictions             -> Evaluation_Metrics/<dataset>/<model>_per_example.csv
  consolidate  all scores              -> Tables/*.csv, *.xlsx, Charts/*.png

The pilot code and pilot results elsewhere in the project are never modified.
Combinations without a complete, verified run are reported as "Pending".
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

csv.field_size_limit(10**9)
SEED = 42
DATASETS = ["newssumm", "cnn_dailymail", "indosum", "newsroom"]
DATASET_LABEL = {"newssumm": "NewsSumm", "cnn_dailymail": "CNN/DailyMail",
                 "indosum": "IndoSum", "newsroom": "Newsroom"}
CHECKPOINTS = {
    "PEGASUS": "google/pegasus-multi_news",
    "BART": "facebook/bart-large-cnn",
    "T5": "google/flan-t5-base",
    "PRIMERA": "allenai/PRIMERA-multinews",
    "LED": "allenai/led-base-16384",
    "BigBird-Pegasus": "google/bigbird-pegasus-large-arxiv",
}
SAGE = "SAGE-MDS RL"
MODELS = [*CHECKPOINTS, SAGE]
MAX_INPUT = {"PRIMERA": 4096, "LED": 4096, "BigBird-Pegasus": 4096}
GEN = {"max_new_tokens": 128, "num_beams": 2, "do_sample": False, "early_stopping": True}
CODE_VERSION = 1

# Same weights as the project's COMPOSITE_REWARD.md.
WEIGHTS = {"rouge1_f1": 0.30, "rouge2_f1": 0.20, "rougeL_f1": 0.25, "bertscore_f1": 0.15,
           "coverage": 0.10, "copy_rate": -0.05, "repetition": -0.05}
METRICS = [f"{m}_{s}" for m in ("rouge1", "rouge2", "rougeL", "bertscore")
           for s in ("precision", "recall", "f1")]


def slug(model: str) -> str:
    return model.replace("-", "_").replace(" ", "_")


# ---------------------------------------------------------------- prepare

def usable(article: str, summary: str) -> bool:
    return len(article) >= 80 and len(summary) >= 10  # thresholds used by colab_pipeline.py


def locate(root: Path, dataset_dir: str, name: str) -> Path:
    """The local copy and the Drive copy keep some files in different subfolders."""
    found = sorted((root / dataset_dir).rglob(name), key=lambda p: (len(p.parts), str(p)))
    if not found:
        raise FileNotFoundError(f"{name} not found under {root / dataset_dir}")
    return found[0]


def iter_cnn(root: Path):
    with open(locate(root, "CNN_DailyMail", "test.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            yield r["id"], r["article"].strip(), r["highlights"].strip()


def iter_indosum(root: Path):
    def join(sents):
        return " ".join(" ".join(map(str, s)) for s in sents)
    for fold in range(1, 6):
        with open(locate(root, "IndoSum", f"test.{fold:02d}.jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                yield f"{fold}:{r['id']}", " ".join(join(p) for p in r["paragraphs"]).strip(), join(r["summary"]).strip()


def iter_newsroom(root: Path):
    with open(locate(root, "Newsroom", "test-stats.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):  # URLs repeat, so the line number is the ID
            r = json.loads(line)
            yield f"newsroom-{i:06d}", (r.get("text") or "").strip(), (r.get("summary") or "").strip()


def write_gz(path: Path, rows) -> int:
    tmp = path.with_suffix(".tmp")
    n = 0
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def prepare(root: Path, out: Path, dataset: str) -> None:
    folder = out / "Prepared"
    folder.mkdir(parents=True, exist_ok=True)
    stats: dict = {"dataset": dataset}
    if dataset == "newssumm":
        source = root / "NewsSumm/Outputs/Tables/NewsSumm_heuristic_clusters_split.csv"
        groups: dict = {"train": {}, "test": {}}
        with open(source, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["split"] in groups:
                    g = groups[r["split"]].setdefault(r["heuristic_cluster_id"], ([], []))
                    if r["article_text"].strip():
                        g[0].append(r["article_text"].strip())
                    if r["human_summary"].strip():
                        g[1].append(r["human_summary"].strip())
        for split, clusters in groups.items():
            rows = [{"id": k, "articles": a, "references": s}
                    for k, (a, s) in sorted(clusters.items()) if len(a) >= 2 and s]
            stats[f"{split}_raw"] = len(clusters)
            stats[f"{split}_kept"] = write_gz(folder / f"newssumm_{split}.jsonl.gz", rows)
    else:
        reader = {"cnn_dailymail": iter_cnn, "indosum": iter_indosum, "newsroom": iter_newsroom}[dataset]
        raw = [0]

        def rows():
            seen = set()
            for key, article, summary in reader(root):
                raw[0] += 1
                if key in seen:
                    raise RuntimeError(f"duplicate id {key}")
                seen.add(key)
                if usable(article, summary):
                    yield {"id": key, "articles": [article], "references": [summary]}
        stats["test_kept"] = write_gz(folder / f"{dataset}_test.jsonl.gz", rows())
        stats["test_raw"] = raw[0]
    (folder / f"{dataset}_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats), flush=True)


def load_examples(out: Path, dataset: str, split: str = "test") -> list[dict]:
    with gzip.open(out / "Prepared" / f"{dataset}_{split}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# ---------------------------------------------------------------- SAGE selector

def sage_train(out: Path, limit: int = 0) -> None:
    """REINFORCE Bernoulli document selector, as in the project's pipeline (one pass)."""
    import torch
    from rouge_score import rouge_scorer
    from sklearn.feature_extraction.text import TfidfVectorizer

    folder = out / "Models" / "SAGE_MDS_RL"
    folder.mkdir(parents=True, exist_ok=True)
    final, ckpt = folder / "policy.npz", folder / "checkpoint.pt"
    if final.exists():
        print("SAGE policy already trained; reusing it", flush=True)
        return
    train = load_examples(out, "newssumm", "train")
    if limit:
        train = train[:limit]
    torch.manual_seed(SEED)
    vec = TfidfVectorizer(max_features=2048, stop_words="english", dtype=np.float32)
    vec.fit(a for e in train for a in e["articles"])
    layer = torch.nn.Linear(len(vec.vocabulary_), 1)
    opt = torch.optim.Adam(layer.parameters(), lr=0.01)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    start, baseline, rewards = 0, 0.0, []
    if ckpt.exists():
        state = torch.load(ckpt, weights_only=False)
        if state["n"] != len(train):
            raise RuntimeError("SAGE checkpoint belongs to different training data")
        layer.load_state_dict(state["layer"]); opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["rng"])
        start, baseline, rewards = state["step"], state["baseline"], state["rewards"]
    t0 = time.time()
    for step in range(start, len(train)):
        e = train[step]
        prob = torch.sigmoid(layer(torch.from_numpy(vec.transform(e["articles"]).toarray())).squeeze(-1))
        dist = torch.distributions.Bernoulli(prob)
        act = dist.sample()
        chosen = [a for a, k in zip(e["articles"], act.tolist()) if k >= 0.5] or e["articles"][:1]
        text = "\n\n".join(chosen)
        reward = max(scorer.score(r, text)["rougeL"].fmeasure for r in e["references"])
        loss = -(dist.log_prob(act).sum() * (reward - baseline))
        opt.zero_grad(); loss.backward(); opt.step()
        baseline = 0.9 * baseline + 0.1 * reward
        rewards.append(reward)
        if (step + 1) % 1000 == 0:
            torch.save({"layer": layer.state_dict(), "opt": opt.state_dict(), "step": step + 1, "n": len(train),
                        "baseline": baseline, "rewards": rewards, "rng": torch.get_rng_state()}, ckpt)
            print(f"SAGE {step + 1}/{len(train)} reward(last 1000)={np.mean(rewards[-1000:]):.4f} "
                  f"{time.time() - t0:.0f}s", flush=True)
    vocab = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
    tmp = folder / "policy_tmp.npz"
    np.savez(tmp, vocab=np.array(vocab), idf=vec.idf_, weight=layer.weight.detach().numpy()[0],
             bias=layer.bias.detach().numpy())
    tmp.replace(final)
    (folder / "training.json").write_text(json.dumps({
        "train_clusters": len(train), "updates": len(train), "seed": SEED, "learning_rate": 0.01,
        "reward": "best ROUGE-L F1 of selected text against human summaries",
        "mean_reward_first_1000": float(np.mean(rewards[:1000])),
        "mean_reward_last_1000": float(np.mean(rewards[-1000:])),
    }, indent=2), encoding="utf-8")
    print("SAGE training finished", flush=True)


def sage_select(out: Path, examples: list[dict]) -> list[dict]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    p = np.load(out / "Models" / "SAGE_MDS_RL" / "policy.npz")
    vec = TfidfVectorizer(vocabulary=p["vocab"].tolist(), stop_words="english", dtype=np.float32)
    vec.idf_ = p["idf"]
    result = []
    for e in examples:
        logits = vec.transform(e["articles"]) @ p["weight"] + p["bias"][0]
        chosen = [a for a, z in zip(e["articles"], logits) if z >= 0] or e["articles"][:1]
        result.append({**e, "articles": chosen, "n_docs": len(e["articles"]), "n_selected": len(chosen)})
    return result


# ---------------------------------------------------------------- generate

def encode(model_name: str, tok, e: dict) -> dict:
    limit = MAX_INPUT.get(model_name, 1024)
    if model_name == "PRIMERA":  # official format: equal share per document, <doc-sep> after each
        sep = tok.convert_tokens_to_ids("<doc-sep>")
        if sep is None or sep == tok.unk_token_id:
            raise RuntimeError("PRIMERA tokenizer has no <doc-sep> token")
        share = (limit - 2) // len(e["articles"]) - 1
        ids = [tok.bos_token_id]
        for a in e["articles"]:
            ids += tok(a, add_special_tokens=False, truncation=True, max_length=share)["input_ids"] + [sep]
        ids.append(tok.eos_token_id)
        return {"input_ids": ids, "global": [int(i == 0 or t == sep) for i, t in enumerate(ids)]}
    text = "\n\n".join(e["articles"])
    if model_name in ("T5", SAGE):
        text = "summarize: " + text
    ids = tok(text, truncation=True, max_length=limit)["input_ids"]
    return {"input_ids": ids, "global": [1] + [0] * (len(ids) - 1)}


def shrink(config):
    """Tiny random-weight config, used only by --tiny code-path tests."""
    t5 = config.model_type == "t5"
    new = (dict(d_model=32, d_ff=64, d_kv=16, num_layers=1, num_decoder_layers=1, num_heads=2) if t5 else
           dict(d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
                decoder_attention_heads=2, encoder_ffn_dim=64, decoder_ffn_dim=64))
    for k, v in new.items():
        setattr(config, k, v)
    if hasattr(config, "attention_window"):
        config.attention_window = [512]
    return config


def load_model(model_name: str, device: str, dtype: str, tiny: bool):
    import torch
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer
    checkpoint = CHECKPOINTS["T5" if model_name == SAGE else model_name]
    tok = AutoTokenizer.from_pretrained(checkpoint)
    if tiny:
        torch.manual_seed(SEED)
        model = AutoModelForSeq2SeqLM.from_config(shrink(AutoConfig.from_pretrained(checkpoint)))
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)
    model = model.to(device=device, dtype=getattr(torch, dtype)).eval()
    return tok, model


def pick_dtype(model_name: str, device: str) -> str:
    import torch
    if device != "cuda":
        return "float32"
    if torch.cuda.get_device_capability()[0] >= 8:  # native bf16 (Ampere and newer)
        return "bfloat16"
    return "float16" if model_name in ("BART", "LED") else "float32"  # the others change output in fp16


def run_batch(model_name: str, tok, model, device: str, batch: list[dict]) -> list[str]:
    import torch
    width = max(len(b["input_ids"]) for b in batch)
    pad = tok.pad_token_id
    ids = torch.tensor([b["input_ids"] + [pad] * (width - len(b["input_ids"])) for b in batch], device=device)
    mask = torch.tensor([[1] * len(b["input_ids"]) + [0] * (width - len(b["input_ids"])) for b in batch], device=device)
    kw = {"input_ids": ids, "attention_mask": mask}
    if model_name in ("PRIMERA", "LED"):
        kw["global_attention_mask"] = torch.tensor(
            [b["global"] + [0] * (width - len(b["global"])) for b in batch], device=device)
    if model_name == "BigBird-Pegasus":
        # The encoder switches itself to full attention on a short input and never switches back.
        enc = model.get_encoder()
        if getattr(enc, "attention_type", None) == "original_full" and width > 1024:
            enc.set_attention_type("block_sparse")
    with torch.inference_mode():
        seq = model.generate(**kw, **GEN)
    return [s.strip() for s in tok.batch_decode(seq, skip_special_tokens=True)]


def batches(encoded: list[dict], budget: int, cap: int):
    cur: list[dict] = []
    for e in encoded:  # longest first, so the first item sets the padded width
        if cur and (len(cur) >= cap or len(cur[0]["input_ids"]) * (len(cur) + 1) > budget):
            yield cur
            cur = []
        cur.append(e)
    if cur:
        yield cur


def generate_rows(model_name, tok, model, device, examples, budget, cap):
    """Yield one output row per example; halves a batch when the GPU runs out of memory."""
    import torch
    examples = sorted(examples, key=lambda e: -sum(map(len, e["articles"])))
    for i in range(0, len(examples), 512):
        chunk = [{**encode(model_name, tok, e), "ex": e} for e in examples[i:i + 512]]
        chunk.sort(key=lambda b: -len(b["input_ids"]))
        todo = list(batches(chunk, budget, cap))
        while todo:
            b = todo.pop(0)
            try:
                texts = run_batch(model_name, tok, model, device, b)
            except torch.cuda.OutOfMemoryError:
                if len(b) == 1:
                    raise
                texts = None
            if texts is None:
                torch.cuda.empty_cache()
                h = len(b) // 2
                todo[:0] = [b[:h], b[h:]]
                continue
            for item, text in zip(b, texts):
                e = item["ex"]
                row = {"id": e["id"], "prediction": text, "input_tokens": len(item["input_ids"])}
                if "n_selected" in e:
                    row.update(n_docs=e["n_docs"], n_selected=e["n_selected"])
                yield row


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line cut short by a disconnect is generated again
    return rows


def fingerprint(examples: list[dict]) -> str:
    h = hashlib.sha256()
    for e in examples:
        h.update(json.dumps([e["id"], e["articles"], e["references"]], ensure_ascii=False).encode())
    return h.hexdigest()


def generate(out: Path, dataset: str, model_name: str, limit: int, budget: int, cap: int, tiny: bool) -> None:
    import torch
    examples = load_examples(out, dataset)
    if limit:
        examples = examples[:limit]
    folder = out / "Predictions" / dataset
    folder.mkdir(parents=True, exist_ok=True)
    path, mpath = folder / f"{slug(model_name)}.jsonl", folder / f"{slug(model_name)}.manifest.json"
    copy_t5 = model_name == SAGE and dataset != "newssumm"
    manifest = {"dataset": dataset, "model": model_name, "examples": len(examples), "data": fingerprint(examples),
                "checkpoint": CHECKPOINTS["T5" if model_name == SAGE else model_name], "gen": GEN,
                "max_input": MAX_INPUT.get(model_name, 1024), "code_version": CODE_VERSION, "tiny": tiny,
                "note": "one document per example: identical to T5 by construction" if copy_t5 else ""}
    old = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else None
    if old and {k: old.get(k) for k in manifest} != manifest:
        raise RuntimeError(f"{path} was made with different data or settings; move it away before rerunning")
    if old and old.get("complete"):
        print(f"{dataset}/{model_name}: already complete", flush=True)
        return
    if copy_t5:
        t5m = folder / "T5.manifest.json"
        if not t5m.exists() or not json.loads(t5m.read_text(encoding="utf-8")).get("complete"):
            raise RuntimeError("run T5 first: SAGE equals T5 when there is one document")
        path.write_bytes((folder / "T5.jsonl").read_bytes())
        mpath.write_text(json.dumps({**manifest, "complete": True}, indent=2), encoding="utf-8")
        print(f"{dataset}/{model_name}: copied from T5 (nothing to select)", flush=True)
        return
    mpath.write_text(json.dumps({**manifest, "complete": False}, indent=2), encoding="utf-8")
    done = {r["id"] for r in read_jsonl(path)}
    todo = [e for e in examples if e["id"] not in done]
    if model_name == SAGE:
        todo = sage_select(out, todo)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = pick_dtype(model_name, device)
    print(f"{dataset}/{model_name}: {len(done)} done, {len(todo)} to go on {device}/{dtype}", flush=True)
    if todo:
        tok, model = load_model(model_name, device, dtype, tiny)
        t0 = last = time.time()
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n" if done else "")
            for n, row in enumerate(generate_rows(model_name, tok, model, device, todo, budget, cap), 1):
                f.write(json.dumps({**row, "dtype": dtype}, ensure_ascii=False) + "\n")
                if time.time() - last > 60 or n == len(todo):
                    f.flush(); os.fsync(f.fileno())
                    last = time.time()
                    print(f"  {n}/{len(todo)} {(last - t0) / n:.3f}s each", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    ids = [r["id"] for r in read_jsonl(path)]
    if sorted(ids) != sorted(e["id"] for e in examples):
        raise RuntimeError(f"{path}: {len(ids)} rows do not match {len(examples)} examples")
    mpath.write_text(json.dumps({**manifest, "complete": True}, indent=2), encoding="utf-8")
    print(f"{dataset}/{model_name}: complete", flush=True)


def benchmark(out: Path, dataset: str, model_name: str, n: int, budget: int, cap: int) -> None:
    """Time a random sample and compare half precision with fp32 on the same inputs."""
    import torch
    from rouge_score import rouge_scorer
    if model_name == SAGE:
        return
    examples = load_examples(out, dataset)
    sample = random.Random(SEED).sample(examples, min(n, len(examples)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = pick_dtype(model_name, device)
    tok, model = load_model(model_name, device, dtype, False)
    t0 = time.time()
    fast = {r["id"]: r["prediction"] for r in generate_rows(model_name, tok, model, device, sample, budget, cap)}
    each = (time.time() - t0) / len(sample)
    sc = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=dataset != "indosum")
    quality = float(np.mean([max(sc.score(r, fast[e["id"]])["rouge1"].fmeasure for r in e["references"]) for e in sample]))
    print(f"sample output: {fast[sample[0]['id']][:300]}", flush=True)
    agree = 1.0
    if dtype != "float32":
        del model
        torch.cuda.empty_cache()
        tok, model = load_model(model_name, device, "float32", False)
        ref = {r["id"]: r["prediction"] for r in generate_rows(model_name, tok, model, device, sample[:16], budget // 2, cap)}
        agree = float(np.mean([sc.score(ref[k], fast[k])["rouge1"].fmeasure for k in ref]))
    row = {"dataset": dataset, "model": model_name, "dtype": dtype, "sample": len(sample),
           "seconds_each": round(each, 4), "estimated_hours": round(each * len(examples) / 3600, 2),
           "sample_rouge1_f1": round(quality, 3), "rouge1_vs_fp32": round(agree, 3), "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    (out / "Logs").mkdir(parents=True, exist_ok=True)
    with open(out / "Logs" / "benchmark.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


# ---------------------------------------------------------------- score

def grams4(text: str) -> set:
    t = re.findall(r"[A-Za-z0-9]+", text.lower())
    return {tuple(t[i:i + 4]) for i in range(len(t) - 3)}


def repetition(text: str) -> float:
    s = [x.strip().lower() for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()]
    return sum(c > 1 for c in Counter(s).values()) / len(s) if len(s) > 1 else 0.0


_SCORER = None


def lexical(job):
    """ROUGE P/R/F from the best-F1 reference, plus the pilot's coverage/copy/repetition definitions."""
    global _SCORER
    pred, refs, source, stem = job
    if _SCORER is None:
        from rouge_score import rouge_scorer
        _SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=stem)
    scores = [_SCORER.score(r, pred) for r in refs]
    row = {}
    for m in ("rouge1", "rouge2", "rougeL"):
        b = max((s[m] for s in scores), key=lambda x: x.fmeasure)
        row.update({f"{m}_precision": b.precision, f"{m}_recall": b.recall, f"{m}_f1": b.fmeasure})
    rw = set(re.findall(r"[A-Za-z0-9]+", " ".join(refs).lower()))
    pw = set(re.findall(r"[A-Za-z0-9]+", pred.lower()))
    g = grams4(pred)
    row["coverage"] = len(rw & pw) / max(len(rw), 1)
    row["copy_rate"] = len(g & grams4(source)) / len(g) if g else 0.0
    row["repetition"] = repetition(pred)
    row["words"] = len(pred.split())
    return row


def bertscores(preds: list[str], refs: list[list[str]], dataset: str) -> np.ndarray:
    """P/R/F per example, from the best-F1 reference (same encoder and layer as the pilot)."""
    import torch
    from bert_score import BERTScorer
    name, layer, lang = (("bert-base-multilingual-cased", 9, "id") if dataset == "indosum"
                         else ("distilbert-base-uncased", 5, "en"))
    gpu = torch.cuda.is_available()
    scorer = BERTScorer(model_type=name, num_layers=layer, lang=lang, batch_size=128 if gpu else 8,
                        device="cuda" if gpu else "cpu")
    result = np.zeros((len(preds), 3))  # an empty prediction keeps zero
    pairs = [(i, p, r) for i, (p, rs) in enumerate(zip(preds, refs)) if p.strip() for r in rs if r.strip()]
    best = np.full(len(preds), -1.0)
    for s in range(0, len(pairs), 20000):
        part = pairs[s:s + 20000]
        prf = torch.stack(scorer.score([x[1] for x in part], [x[2] for x in part]), 1).cpu().numpy()
        for (i, _, _), v in zip(part, prf):
            if v[2] > best[i]:
                best[i], result[i] = v[2], v
    return result


def score(out: Path, dataset: str, model_name: str, workers: int) -> None:
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    folder = out / "Predictions" / dataset
    manifest = json.loads((folder / f"{slug(model_name)}.manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise RuntimeError(f"{dataset}/{model_name}: predictions are incomplete")
    target = out / "Evaluation_Metrics" / dataset
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{slug(model_name)}_per_example.csv"
    digest = hashlib.sha256((folder / f"{slug(model_name)}.jsonl").read_bytes()).hexdigest()
    mark = path.with_suffix(".sha256")
    if path.exists() and mark.exists() and mark.read_text() == digest:
        print(f"{dataset}/{model_name}: already scored", flush=True)
        return
    preds = {r["id"]: r for r in read_jsonl(folder / f"{slug(model_name)}.jsonl")}
    examples = [e for e in load_examples(out, dataset) if e["id"] in preds]
    if len(examples) != manifest["examples"]:
        raise RuntimeError(f"{dataset}/{model_name}: predictions do not match the prepared test set")
    texts = [preds[e["id"]]["prediction"] for e in examples]
    stem = dataset != "indosum"
    jobs = ((t, e["references"], "\n\n".join(e["articles"]), stem) for t, e in zip(texts, examples))
    if len(examples) < 200 or workers < 2:
        rows = [lexical(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(lexical, jobs, chunksize=100))
    frame = pd.DataFrame(rows)
    frame[["bertscore_precision", "bertscore_recall", "bertscore_f1"]] = bertscores(
        texts, [e["references"] for e in examples], dataset)
    frame.insert(0, "id", [e["id"] for e in examples])
    frame.insert(0, "model", model_name)
    frame.insert(0, "dataset", DATASET_LABEL[dataset])
    frame["reward"] = sum(w * frame[k] for k, w in WEIGHTS.items())
    if frame.isna().any().any():
        raise RuntimeError("NaN in scores")
    frame.to_csv(path, index=False)
    mark.write_text(digest)
    print(f"{dataset}/{model_name}: scored {len(frame)}, reward {frame['reward'].mean():.4f}", flush=True)


# ---------------------------------------------------------------- consolidate

SCHEMES = {
    "project formula": WEIGHTS,
    "equal quality weights": {"rouge1_f1": .25, "rouge2_f1": .25, "rougeL_f1": .25, "bertscore_f1": .25},
    "no penalties": {k: v for k, v in WEIGHTS.items() if v > 0},
    "stronger penalties": {**WEIGHTS, "copy_rate": -0.15, "repetition": -0.15},
    "semantic-heavy": {"rouge1_f1": .15, "rouge2_f1": .10, "rougeL_f1": .15, "bertscore_f1": .50,
                       "coverage": .10, "copy_rate": -0.05, "repetition": -0.05},
}


def consolidate(out: Path) -> None:
    import pandas as pd
    tables, rng = out / "Tables", np.random.default_rng(SEED)
    tables.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in DATASETS:
        for m in MODELS:
            p = out / "Evaluation_Metrics" / d / f"{slug(m)}_per_example.csv"
            mp = out / "Predictions" / d / f"{slug(m)}.manifest.json"
            row = {"dataset": DATASET_LABEL[d], "model": m, "status": "Pending", "examples": 0}
            if p.exists() and mp.exists():
                man, f = json.loads(mp.read_text(encoding="utf-8")), pd.read_csv(p)
                full = json.loads((out / "Prepared" / f"{d}_stats.json").read_text(encoding="utf-8"))["test_kept"]
                row["examples"] = len(f)
                row["status"] = ("TEST ONLY (random weights)" if man["tiny"] else
                                 "Complete" if len(f) == full else f"Partial ({len(f)} of {full})")
                for k in [*METRICS, "coverage", "copy_rate", "repetition", "words", "reward"]:
                    row[k] = f[k].mean()
                r = f["reward"].to_numpy()
                boot = [r[rng.integers(0, len(r), len(r))].mean() for _ in range(500)]
                row["reward_ci_low"], row["reward_ci_high"] = np.percentile(boot, [2.5, 97.5])
                row["note"] = man["note"]
            rows.append(row)
    frame = pd.DataFrame(rows)
    for c in [*METRICS, "coverage", "copy_rate", "repetition", "words", "reward", "reward_ci_low", "reward_ci_high", "note"]:
        if c not in frame:
            frame[c] = np.nan
    frame["rank_in_dataset"] = frame.groupby("dataset")["reward"].rank(ascending=False, method="min")
    frame.to_csv(tables / "all_28_results.csv", index=False)
    for d in DATASETS:
        frame[frame["dataset"].eq(DATASET_LABEL[d])].to_csv(tables / f"{d}_results.csv", index=False)
    sens = []
    for d, g in frame.dropna(subset=["reward"]).groupby("dataset", sort=False):
        for name, w in SCHEMES.items():
            s = sum(v * g[k] for k, v in w.items())
            for m, v, r in zip(g["model"], s, s.rank(ascending=False, method="min")):
                sens.append({"dataset": d, "scheme": name, "model": m, "score": v, "rank": int(r)})
    sens = pd.DataFrame(sens, columns=["dataset", "scheme", "model", "score", "rank"])
    sens.to_csv(tables / "reward_weight_sensitivity.csv", index=False)

    with pd.ExcelWriter(tables / "Full_Evaluation_Results.xlsx", engine="openpyxl") as xl:
        frame.to_excel(xl, sheet_name="All 28", index=False)
        for d in DATASETS:
            frame[frame["dataset"].eq(DATASET_LABEL[d])].to_excel(xl, sheet_name=DATASET_LABEL[d].replace("/", "-"), index=False)
        for metric in ["rouge1_f1", "rouge2_f1", "rougeL_f1", "bertscore_f1", "reward"]:
            frame.pivot(index="model", columns="dataset", values=metric).reindex(
                index=MODELS, columns=list(DATASET_LABEL.values())).to_excel(xl, sheet_name=metric)
        sens.to_excel(xl, sheet_name="Reward sensitivity", index=False)
        pd.DataFrame({"component": list(WEIGHTS), "weight": list(WEIGHTS.values())}).to_excel(
            xl, sheet_name="Reward weights", index=False)
        for ws in xl.book.worksheets:
            ws.freeze_panes = "C2" if ws.title in {"All 28", *[v.replace("/", "-") for v in DATASET_LABEL.values()]} else "B2"
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(34, max(len(str(c.value or "")) if not isinstance(c.value, float) else 9 for c in col) + 2)
                for c in col:
                    if isinstance(c.value, float):
                        c.number_format = "0.0000"
    charts(out, frame)
    print(frame["status"].value_counts().to_string(), flush=True)


def charts(out: Path, frame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    folder = out / "Charts"
    folder.mkdir(parents=True, exist_ok=True)
    ink, muted, blue, line = "#191919", "#666666", "#257de0", "#e4e4e4"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": ink, "axes.edgecolor": line})
    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    labels = list(DATASET_LABEL.values())
    flag = "" if frame["status"].eq("Complete").all() else "  (incomplete run: see status column)"

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), layout="constrained")
    for ax, (k, title) in zip(axes.flat, [("rouge1_f1", "ROUGE-1 F1"), ("rouge2_f1", "ROUGE-2 F1"),
                                          ("rougeL_f1", "ROUGE-L F1"), ("bertscore_f1", "BERTScore F1")]):
        v = frame.pivot(index="model", columns="dataset", values=k).reindex(index=MODELS, columns=labels).to_numpy(float)
        ok = np.isfinite(v)
        lo, hi = (np.nanmin(v), np.nanmax(v)) if ok.any() else (0, 1)
        hi = hi if hi > lo else lo + 1e-6
        ax.imshow(np.ma.masked_invalid(v), cmap=ramp, vmin=lo, vmax=hi, aspect="auto")
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                dark = ok[i, j] and (v[i, j] - lo) / (hi - lo) > 0.45
                ax.text(j, i, f"{v[i, j]:.3f}" if ok[i, j] else "pending", ha="center", va="center",
                        color="white" if dark else (ink if ok[i, j] else muted))
        ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(MODELS)), MODELS)
        ax.set_xticks(np.arange(-.5, len(labels)), minor=True); ax.set_yticks(np.arange(-.5, len(MODELS)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False); ax.set_title(title, loc="left", color=ink)
    fig.suptitle("Darker means higher within each panel" + flag, x=0.01, ha="left", color=muted, fontsize=10)
    fig.savefig(folder / "metric_heatmaps.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True, sharex=True, layout="constrained")
    for ax, d in zip(axes, labels):
        g = frame[frame["dataset"].eq(d)].set_index("model").reindex(MODELS)
        y, v = np.arange(len(MODELS)), g["reward"].to_numpy(float)
        ax.barh(y, np.nan_to_num(v), height=0.5, color=blue)
        err = np.nan_to_num(np.vstack([v - g["reward_ci_low"], g["reward_ci_high"] - v]).astype(float)).clip(0)
        ax.errorbar(np.nan_to_num(v), y, xerr=err, fmt="none", ecolor=ink, elinewidth=1)
        for i, x in enumerate(v):
            ax.text((x + err[1, i] if np.isfinite(x) else 0) + 0.008, i, f"{x:.3f}" if np.isfinite(x) else "pending",
                    va="center", color=ink if np.isfinite(x) else muted, fontsize=9)
        ax.set_yticks(y, MODELS); ax.set_title(d, loc="left", color=ink)
        ax.grid(axis="x", color=line, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
        ax.spines[["top", "right", "bottom"]].set_visible(False); ax.set_xlabel("Mean reward (95% interval)")
    top = np.nanmax(frame["reward_ci_high"].to_numpy(float)) if frame["reward"].notna().any() else 0.5
    axes[0].set_xlim(0, top * 1.22); axes[0].invert_yaxis()
    fig.suptitle("Composite reward by model" + flag, x=0.01, ha="left", color=ink)
    fig.savefig(folder / "reward_by_dataset.png", dpi=180); plt.close(fig)


# ---------------------------------------------------------------- command line

def main() -> None:
    here = Path(__file__).resolve()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["prepare", "sage-train", "benchmark", "generate", "score", "consolidate"])
    p.add_argument("--root", type=Path, default=here.parents[2], help="project folder holding the datasets")
    p.add_argument("--out", type=Path, default=here.parents[1], help="Full_Evaluation folder")
    p.add_argument("--dataset", nargs="+", choices=DATASETS, default=DATASETS)
    p.add_argument("--model", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--limit", type=int, default=0, help="first N examples only (results are marked Partial)")
    p.add_argument("--token-budget", type=int, default=16384, help="padded input tokens per batch")
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--tiny", action="store_true", help="random tiny models, for code tests in a scratch --out only")
    a = p.parse_args()
    if a.tiny and a.out.resolve() == here.parents[1]:
        p.error("--tiny needs a separate --out, so test output never mixes with results")
    if a.stage == "sage-train":
        return sage_train(a.out, a.limit)
    if a.stage == "consolidate":
        return consolidate(a.out)
    for d in a.dataset:
        if a.stage == "prepare":
            prepare(a.root, a.out, d)
            continue
        for m in a.model:
            if a.stage == "benchmark":
                benchmark(a.out, d, m, a.limit or 48, a.token_budget, a.max_batch)
            elif a.stage == "generate":
                generate(a.out, d, m, a.limit, a.token_budget, a.max_batch, a.tiny)
            else:
                score(a.out, d, m, a.workers)


if __name__ == "__main__":
    main()
