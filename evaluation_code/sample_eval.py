"""Evaluate all 7 models on growing random samples: 100, 200, 500, 1000, ... up to the full test sets.

Each round covers every model and dataset, so stopping at any time still leaves one complete table in
which all models were tested on the same examples. Samples are nested (seed 42): a later round only
generates the examples that the earlier rounds did not have. Finished predictions from the full run are
reused. Model settings and metrics are those of full_eval.py.

Output: Sample/Predictions, Sample/Scores, Tables/sample_round_<n>.csv, Tables/sample_latest.csv
"""
import argparse
import json
import lzma
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import full_eval as fe

ROUNDS = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 108633]
ORDER = ["BART", "LED", "T5", "PEGASUS", "PRIMERA", "BigBird-Pegasus"]
SPLIT = [["BART", "LED", "T5", "PEGASUS"], ["PRIMERA", "BigBird-Pegasus"]]  # similar total time on two GPUs
DEADLINE = float("inf")


def load_sample(out: Path, d: str) -> tuple:
    """Examples in their fixed random order, and the full test-set size."""
    packed = out / "Prepared" / f"{d}_sample.jsonl.xz"  # already in the same random order
    if packed.exists():
        with lzma.open(packed, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        return rows, json.loads((out / "Prepared" / f"{d}_stats.json").read_text(encoding="utf-8"))["test_kept"]
    examples = fe.load_examples(out, d)
    return random.Random(fe.SEED).sample(examples, len(examples)), len(examples)


def predictions(out: Path, d: str, m: str) -> dict:
    """Saved rows by id: sample rows, plus any rows the full run already produced."""
    rows = {}
    for folder in (out / "Predictions", out / "Sample" / "Predictions"):
        rows.update({r["id"]: r for r in fe.read_jsonl(folder / d / f"{fe.slug(m)}.jsonl")})
    return rows


def generate(out, data, n, name, datasets, budget, cap, tiny) -> None:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded = None
    # SAGE uses the T5 checkpoint. With one document per example it equals T5, so only NewsSumm is generated.
    jobs = [(name, d) for d in datasets] + ([(fe.SAGE, "newssumm")] if name == "T5" and "newssumm" in datasets else [])
    for m, d in jobs:
        have = predictions(out, d, m)
        todo = [e for e in data[d][:n] if e["id"] not in have]
        if not todo:
            continue
        if m == fe.SAGE:
            todo = fe.sage_select(out, todo)
        dtype = fe.pick_dtype(m, device)
        loaded = loaded or fe.load_model(m, device, dtype, tiny)
        path = out / "Sample" / "Predictions" / d / f"{fe.slug(m)}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = last = time.time()
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n")  # ends a line cut short by a disconnect; blank lines are ignored
            for row in fe.generate_rows(m, *loaded, device, todo, budget, cap):
                f.write(json.dumps({**row, "dtype": dtype}, ensure_ascii=False) + "\n")
                if time.time() > DEADLINE:
                    print("Time limit reached; finished work is saved", flush=True)
                    sys.exit(3)
                if time.time() - last > 60:
                    f.flush(); os.fsync(f.fileno()); last = time.time()
        print(f"  {d}/{m}: {len(todo)} generated, {(time.time() - t0) / len(todo):.2f}s each", flush=True)
    del loaded
    if device == "cuda":
        torch.cuda.empty_cache()


def score(out, data, n, d, m) -> pd.DataFrame:
    path = out / "Sample" / "Scores" / d / f"{fe.slug(m)}.csv"
    old = pd.read_csv(path, dtype={"id": str}) if path.exists() else pd.DataFrame(columns=["id"])
    preds = predictions(out, d, "T5" if m == fe.SAGE and d != "newssumm" else m)
    sample, known = data[d][:n], set(old["id"])
    todo = [e for e in sample if str(e["id"]) not in known]
    if todo:
        texts = [preds[e["id"]]["prediction"] for e in todo]  # KeyError here means a prediction is missing
        fe._SCORER = None  # the stemmer setting differs by dataset
        new = pd.DataFrame([fe.lexical((t, e["references"], "\n\n".join(e["articles"]), d != "indosum")) for t, e in zip(texts, todo)])
        new[["bertscore_precision", "bertscore_recall", "bertscore_f1"]] = fe.bertscores(texts, [e["references"] for e in todo], d)
        new.insert(0, "id", [str(e["id"]) for e in todo])
        new["reward"] = sum(w * new[k] for k, w in fe.WEIGHTS.items())
        old = pd.concat([old, new], ignore_index=True) if len(old) else new
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp"); old.to_csv(tmp, index=False); tmp.replace(path)
    frame = old[old["id"].isin({str(e["id"]) for e in sample})]
    if len(frame) != len(sample) or frame.isna().any().any():
        raise RuntimeError(f"{d}/{m}: {len(frame)} scored rows for {len(sample)} examples, or missing values")
    return frame


def table(out, data, sizes, n, datasets) -> pd.DataFrame:
    rows = []
    for d in datasets:
        for m in fe.MODELS:
            f = score(out, data, n, d, m); r = f["reward"].to_numpy(); rng = np.random.default_rng(fe.SEED)
            boot = [r[rng.integers(0, len(r), len(r))].mean() for _ in range(500)]
            rows.append({"dataset": fe.DATASET_LABEL[d], "model": m, "examples": len(f), "test_set": sizes[d],
                         **{k: f[k].mean() for k in ["reward", "rouge1_f1", "rouge2_f1", "rougeL_f1", "bertscore_f1", "coverage",
                                                     "copy_rate", "repetition", "words"]},
                         "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5)})
    t = pd.DataFrame(rows)
    t["rank"] = t.groupby("dataset")["reward"].rank(ascending=False, method="min").astype(int)
    return t.round(5)


def main() -> None:
    here = Path(__file__).resolve()
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=here.parents[1])
    p.add_argument("--rounds", nargs="+", type=int, default=ROUNDS)
    p.add_argument("--dataset", nargs="+", choices=fe.DATASETS, default=fe.DATASETS)
    p.add_argument("--model", nargs="+", choices=ORDER, default=ORDER)
    p.add_argument("--generate-only", action="store_true")
    p.add_argument("--deadline", type=float, default=float("inf"), help="stop cleanly at this Unix time")
    p.add_argument("--workers", type=int, default=0, help="processes for generation; 0 means one per GPU, at most 2")
    p.add_argument("--token-budget", type=int, default=16384)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--tiny", action="store_true", help="random tiny models, for code tests in a scratch --out only")
    a = p.parse_args()
    if a.tiny and a.out.resolve() == here.parents[1]:
        p.error("--tiny needs a separate --out")
    global DEADLINE
    DEADLINE = a.deadline
    data, sizes = {}, {}
    for d in a.dataset:
        data[d], sizes[d] = load_sample(a.out, d)
    if not a.workers:
        import torch
        a.workers = max(1, min(2, torch.cuda.device_count()))
    (a.out / "Tables").mkdir(parents=True, exist_ok=True)
    for n in a.rounds:
        t0 = time.time()
        print(f"ROUND {n}", flush=True)
        if a.workers == 2 and not a.generate_only:
            runs = [subprocess.Popen([sys.executable, str(here), "--out", str(a.out), "--rounds", str(n), "--generate-only", "--workers", "1",
                                      "--deadline", str(a.deadline), "--token-budget", str(a.token_budget), "--max-batch", str(a.max_batch),
                                      "--dataset", *a.dataset, "--model", *names, *(["--tiny"] if a.tiny else [])],
                                     env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}) for i, names in enumerate(SPLIT)]
            codes = [r.wait() for r in runs]
            if any(codes):
                sys.exit(3 if set(codes) <= {0, 3} else 1)
        else:
            for name in a.model:
                generate(a.out, data, n, name, a.dataset, a.token_budget, a.max_batch, a.tiny)
        if a.generate_only:
            continue
        t = table(a.out, data, sizes, n, a.dataset)
        for name in (f"sample_round_{n}.csv", "sample_latest.csv"):
            t.to_csv(a.out / "Tables" / name, index=False)
        print(t[["dataset", "model", "examples", "rouge1_f1", "rougeL_f1", "bertscore_f1", "reward", "rank"]].to_string(index=False))
        print(f"ROUND {n} complete in {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
