"""CoheraText: re-implementation of the model proposed in

  M. Motghare, M. Agarwal, A. Agrawal, "Summarizing India's News: IndoSumm and CoheraText for
  Multi-Document Abstractive Summarization", IETE Technical Review, 2026.
  https://doi.org/10.1080/02564602.2026.2703143

No trained weights are published, so the model is built from the equations in Section 4 and trained here.

  4.2 hierarchical encoder   h_ij = Transformer_sent(s_ij),  H_i = Transformer_doc([h_i1 .. h_in])
  4.3 cross-doc alignment    A_ij = softmax(H_i Wq (H_j Wk)^T) H_j Wv,  H~_i = Concat(H_i, A_ij), j != i
  4.4 memory                 r_t = softmax(q_t M^T) M
  4.5 fusion gate            g_t = sigmoid(Wg [h~_t; r_t] + bg),  h^_t = g_t * h~_t + (1 - g_t) * r_t
  4.6 loss                   L = L_CE + lambda1 * L_cov + lambda2 * L_fact

What differs from the paper, and why, is linked in the README of this folder.

  python models/CoheraText/coheratext.py train    --steps 1000
  python models/CoheraText/coheratext.py generate --dataset newssumm --limit 200
  python models/CoheraText/coheratext.py train    --plain      control: same training, no CoheraText modules
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import data as D  # noqa: E402

NAME = "CoheraText"
PLAIN = "T5 fine-tuned (control)"
BACKBONE = "google/flan-t5-base"
MAX_DOCS = 5            # the paper uses clusters of 3-5 documents
MAX_DOC_TOKENS = 384
MAX_SENTENCES = 64
MAX_TARGET = 128        # same output limit as the other seven models (paper: 256)
MEMORY_SLOTS = 16
LAMBDA_COV, LAMBDA_FACT = 0.1, 0.1  # the paper gives no values
SEED = 42


# ------------------------------------------------------------ input preparation

def shingles(text: str) -> set:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + 5]) for i in range(max(1, len(w) - 4))}


def deduplicate(articles: list[str], threshold: float = 0.8) -> list[str]:
    """Drop near-copies (exact Jaccard on word 5-grams; the paper approximates this with MinHash)."""
    kept: list[tuple[str, set]] = []
    for a in articles:
        s = shingles(a)
        if all(len(s & k) / len(s | k) < threshold for _, k in kept):
            kept.append((a, s))
    return [a for a, _ in kept]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()] or [text.strip() or "."]


def encode_document(tok, text: str) -> tuple[list[int], list[int]]:
    """Token ids and the sentence number of every token. Whole sentences only, as in the paper."""
    ids = tok("summarize: ", add_special_tokens=False)["input_ids"]
    sent = [0] * len(ids)
    room = MAX_DOC_TOKENS - 1
    for n, s in enumerate(split_sentences(text)[:MAX_SENTENCES]):
        t = tok(s, add_special_tokens=False)["input_ids"]
        if len(ids) + len(t) > room:
            if n:
                break
            t = t[:room - len(ids)]
        ids += t
        sent += [n] * len(t)
    return ids + [tok.eos_token_id], sent + [sent[-1]]


# ------------------------------------------------------------ model

class LoRALinear(nn.Module):
    """Frozen linear layer plus a small trainable low-rank update."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: int = 32):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / rank)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    @property
    def weight(self):  # transformers looks at .weight for the dtype
        return self.base.weight

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale


class CrossDocumentAlignment(nn.Module):
    """Every sentence of document i attends to the sentences of every other document j (Section 4.3)."""

    def __init__(self, d: int):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.out = nn.Linear(2 * d, d)

    def forward(self, docs: list[torch.Tensor]) -> list[torch.Tensor]:
        result = []
        for i, hi in enumerate(docs):
            others = []
            for j, hj in enumerate(docs):
                if j != i:
                    a = torch.softmax(self.q(hi) @ self.k(hj).T / hi.shape[-1] ** 0.5, dim=-1)
                    others.append(a @ self.v(hj))
            # the number of documents varies, so the A_ij are averaged before Concat(H_i, A_i)
            mixed = torch.stack(others).mean(0) if others else torch.zeros_like(hi)
            result.append(self.out(torch.cat([hi, mixed], dim=-1)))
        return result


class MemoryFusionHead(nn.Module):
    """Memory read (4.4), fusion gate (4.5) and the output projection Wo. Replaces the decoder's LM head."""

    def __init__(self, d: int, slots: int, lm_head: nn.Linear):
        super().__init__()
        self.slots = nn.Parameter(torch.randn(slots, d) * 0.02)
        self.write_k, self.write_v = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.query = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(2 * d, d)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 4.0)  # starts at g = 0.98, close to the pretrained decoder
        self.lm_head = lm_head
        self.memory = None  # (clusters, slots, d), set for each batch of clusters
        self.last_gate = None

    @property
    def weight(self):
        return self.lm_head.weight

    def write(self, sentences: torch.Tensor) -> torch.Tensor:
        """Fill the memory matrix M from all aligned sentence vectors of one cluster."""
        a = torch.softmax(self.slots @ self.write_k(sentences).T / sentences.shape[-1] ** 0.5, dim=-1)
        return self.slots + a @ self.write_v(sentences)

    def forward(self, h):
        m = self.memory
        if m.shape[0] != h.shape[0]:  # beam search repeats every cluster
            m = m.repeat_interleave(h.shape[0] // m.shape[0], dim=0)
        r = torch.softmax(self.query(h) @ m.transpose(1, 2) / h.shape[-1] ** 0.5, dim=-1) @ m
        g = torch.sigmoid(self.gate(torch.cat([h, r], dim=-1)))
        self.last_gate = g.detach().mean()
        return self.lm_head(g * h + (1 - g) * r)


class CoheraText(nn.Module):
    def __init__(self, plain: bool = False, backbone: str = BACKBONE):
        super().__init__()
        from transformers import AutoTokenizer, T5ForConditionalGeneration
        self.plain = plain
        self.cache: Path | None = None
        self.tok = AutoTokenizer.from_pretrained(backbone)
        self.t5 = T5ForConditionalGeneration.from_pretrained(backbone, attn_implementation="eager")
        self.t5.requires_grad_(False)
        d = self.t5.config.d_model
        torch.manual_seed(SEED)
        for block in self.t5.decoder.block:
            for att in (block.layer[0].SelfAttention, block.layer[1].EncDecAttention):
                att.q, att.v = LoRALinear(att.q), LoRALinear(att.v)
        if not plain:
            self.position = nn.Embedding(MAX_SENTENCES, d)
            nn.init.normal_(self.position.weight, std=0.02)
            layer = nn.TransformerEncoderLayer(d, 8, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.document_encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.align = CrossDocumentAlignment(d)
            self.to_tokens = nn.Linear(d, d)
            nn.init.zeros_(self.to_tokens.weight)
            nn.init.zeros_(self.to_tokens.bias)
            self.t5.lm_head = MemoryFusionHead(d, MEMORY_SLOTS, self.t5.lm_head)

    def trainable(self) -> dict[str, torch.Tensor]:
        return {n: p for n, p in self.named_parameters() if p.requires_grad}

    def encode_tokens(self, ids: list[int]) -> torch.Tensor:
        """Pretrained encoder on one document. It is frozen, so its output can be cached for training."""
        path = None
        if self.cache:
            path = self.cache / (hashlib.md5(json.dumps(ids).encode()).hexdigest() + ".pt")
            if path.exists():
                return torch.load(path, weights_only=True).to(self.t5.device, torch.float32)
        with torch.no_grad():
            states = self.t5.encoder(input_ids=torch.tensor([ids], device=self.t5.device)).last_hidden_state[0]
        if path:
            torch.save(states.half().cpu(), path)
        return states

    def encode_cluster(self, articles: list[str]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Token states the decoder attends to, and the memory matrix of the cluster."""
        device = self.t5.device
        docs = [encode_document(self.tok, a) for a in deduplicate(articles)[:MAX_DOCS]]
        tokens = [self.encode_tokens(ids) for ids, _ in docs]
        if self.plain:
            return torch.cat(tokens), None
        index = [torch.tensor(s, device=device) for _, s in docs]
        hidden = []
        for t, s in zip(tokens, index):
            count = int(s.max()) + 1
            pooled = torch.zeros(count, t.shape[1], device=device).index_add_(0, s, t)
            pooled = pooled / torch.bincount(s, minlength=count).unsqueeze(1)
            pooled = pooled + self.position.weight[:count]
            hidden.append(self.document_encoder(pooled.unsqueeze(0))[0])
        aligned = self.align(hidden)
        tokens = [t + self.to_tokens(h)[s] for t, h, s in zip(tokens, aligned, index)]
        return torch.cat(tokens), self.t5.lm_head.write(torch.cat(aligned))

    def encode(self, clusters: list[list[str]]):
        from transformers.modeling_outputs import BaseModelOutput
        parts = [self.encode_cluster(c) for c in clusters]
        states = nn.utils.rnn.pad_sequence([p[0] for p in parts], batch_first=True)
        mask = torch.zeros(states.shape[:2], dtype=torch.long, device=states.device)
        for n, (s, _) in enumerate(parts):
            mask[n, :len(s)] = 1
        if not self.plain:
            self.t5.lm_head.memory = torch.stack([p[1] for p in parts])
        return BaseModelOutput(last_hidden_state=states), mask

    def losses(self, articles: list[str], summary: str) -> dict[str, torch.Tensor]:
        enc, mask = self.encode([articles])
        labels = self.tok(summary, truncation=True, max_length=MAX_TARGET, return_tensors="pt")["input_ids"].to(mask.device)
        out = self.t5(encoder_outputs=enc, attention_mask=mask, labels=labels, output_attentions=not self.plain,
                      use_cache=False)
        if self.plain:
            return {"ce": out.loss, "total": out.loss}
        # coverage: attention that returns to source tokens already attended to
        att = out.cross_attentions[-1][0].mean(0)
        before = torch.cumsum(att, 0) - att
        cov = torch.minimum(att, before).sum(-1).mean()
        # factual term: 1 - greedy-matching F1 between expected output embeddings and gold embeddings.
        # This is BERTScore's formula on the backbone's own embeddings, so gradients can reach the decoder.
        table = self.t5.shared.weight
        pred = F.normalize(torch.softmax(out.logits[0], -1) @ table, dim=-1)
        sim = pred @ F.normalize(table[labels[0]], dim=-1).T
        p, r = sim.max(1).values.mean(), sim.max(0).values.mean()
        fact = 1 - 2 * p * r / (p + r).clamp(min=1e-6)
        return {"ce": out.loss, "cov": cov, "fact": fact, "total": out.loss + LAMBDA_COV * cov + LAMBDA_FACT * fact}

    @torch.no_grad()
    def summarize(self, clusters: list[list[str]]) -> list[str]:
        enc, mask = self.encode(clusters)
        seq = self.t5.generate(encoder_outputs=enc, attention_mask=mask, **D.GEN)
        return [s.strip() for s in self.tok.batch_decode(seq, skip_special_tokens=True)]


# ------------------------------------------------------------ training

def weights_dir(plain: bool) -> Path:
    return D.OUTPUT / ("t5_finetuned" if plain else "coheratext")


def save(model: CoheraText, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({k: v.detach().cpu() for k, v in model.trainable().items()}, tmp)
    tmp.replace(path)


def validation_loss(model: CoheraText, examples: list[dict]) -> float:
    model.eval()
    with torch.no_grad():
        total = sum(model.losses(e["articles"], e["references"][0])["ce"].item() for e in examples)
    model.train()
    return total / len(examples)


def train(a) -> None:
    """AdamW, 10% linear warm-up, linear decay and clipping at 1.0 (Table 6), on NewsSumm training clusters."""
    folder = weights_dir(a.plain)
    folder.mkdir(parents=True, exist_ok=True)
    def keys(e):
        return {" ".join(re.findall(r"\w+", t.lower())) for t in e["articles"] + e["references"]}
    test = set().union(*map(keys, D.load_examples("newssumm")))
    rows = D.load_examples("newssumm", "train")
    random.Random(SEED).shuffle(rows)
    rows = [e for e in rows[:a.valid + a.steps + 200] if not keys(e) & test]  # no text shared with the test set
    del test
    valid, rows = rows[:a.valid], rows[a.valid:]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CoheraText(a.plain).to(device).train()
    if a.cache:
        model.cache = Path(a.cache)
        model.cache.mkdir(parents=True, exist_ok=True)
    params = model.trainable()
    lora = [p for n, p in params.items() if n.endswith((".a", ".b"))]
    new = [p for n, p in params.items() if not n.endswith((".a", ".b"))]
    groups = [{"params": lora, "lr": a.lr_lora}] + ([{"params": new, "lr": a.lr}] if new else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    updates = a.steps // a.accumulate
    warm = max(1, updates // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda u: min((u + 1) / warm, max(0.0, (updates - u) / max(1, updates - warm))))
    print(f"{device}: {sum(p.numel() for p in params.values()) / 1e6:.1f}M trainable of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters, {updates} updates", flush=True)
    pick = random.Random(SEED)
    log, best, sums, t0 = [], float("inf"), {}, time.time()
    first, resume = 1, folder / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["steps"] != a.steps:
            raise RuntimeError(f"{resume} belongs to a run with --steps {state['steps']}")
        model.load_state_dict(state["model"], strict=False)
        opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        torch.set_rng_state(state["rng"]); pick.setstate(state["pick"])
        first, log, best, t0 = state["step"] + 1, state["log"], state["best"], time.time() - state["log"][-1]["seconds"]
        print(f"resuming after step {state['step']}", flush=True)
    else:
        start = validation_loss(model, valid)
        log.append({"step": 0, "valid_ce": start, "seconds": 0})
        print(f"step 0 valid_ce={start:.4f}", flush=True)
    for step in range(first, a.steps + 1):
        e = rows[(step - 1) % len(rows)]
        parts = model.losses(e["articles"], pick.choice(e["references"]))
        (parts["total"] / a.accumulate).backward()
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v.item()
        if step % a.accumulate == 0:
            nn.utils.clip_grad_norm_(params.values(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % a.every == 0 or step == a.steps:
            v = validation_loss(model, valid)
            n = (step - 1) % a.every + 1
            row = {"step": step, "valid_ce": v, **{f"train_{k}": s / n for k, s in sums.items()},
                   "seconds": round(time.time() - t0)}
            if not a.plain:
                row["mean_gate"] = float(model.t5.lm_head.last_gate)
            sums = {}
            log.append(row)
            if v < best:
                best = v
                save(model, folder / "best.pt")
            print(json.dumps(row), flush=True)
            tmp = resume.with_suffix(".tmp")
            torch.save({"steps": a.steps, "step": step, "log": log, "best": best, "opt": opt.state_dict(),
                        "model": {k: p.detach() for k, p in params.items()}, "sched": sched.state_dict(),
                        "rng": torch.get_rng_state(), "pick": pick.getstate()}, tmp)
            tmp.replace(resume)
            (folder / "training_log.json").write_text(json.dumps(
                {"settings": {k: str(x) for k, x in vars(a).items() if k not in ("run", "cache")}, "best_valid_ce": best,
                 "train_clusters_used": min(step, len(rows)), "log": log}, indent=2), encoding="utf-8")


def generate(a) -> None:
    name = PLAIN if a.plain else NAME
    examples = D.sample(a.dataset, a.limit)
    path = D.prediction_path(a.dataset, name)
    done = {r["id"] for r in D.read_jsonl(path)}
    todo = [e for e in examples if e["id"] not in done]
    model = CoheraText(a.plain)
    state = torch.load(weights_dir(a.plain) / "best.pt", map_location="cpu", weights_only=True)
    if set(state) != set(model.trainable()):
        raise RuntimeError("saved weights do not match this model")
    model.load_state_dict(state, strict=False)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for n in range(0, len(todo), a.batch):
            part = todo[n:n + a.batch]
            for e, text in zip(part, model.summarize([e["articles"] for e in part])):
                f.write(json.dumps({"id": e["id"], "prediction": text}, ensure_ascii=False) + "\n")
            f.flush()
            if (n // a.batch) % 20 == 0:
                print(f"{a.dataset} {n + len(part)}/{len(todo)} {(time.time() - t0) / (n + len(part)):.1f}s each", flush=True)
    print(f"{a.dataset}: {len(examples)} predictions ready", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    t = sub.add_parser("train")
    t.add_argument("--steps", type=int, default=1000, help="training clusters to process")
    t.add_argument("--accumulate", type=int, default=4, help="clusters per update (paper: 32)")
    t.add_argument("--lr", type=float, default=3e-4, help="new modules")
    t.add_argument("--lr-lora", type=float, default=1e-3)
    t.add_argument("--valid", type=int, default=40, help="training clusters held out for validation")
    t.add_argument("--every", type=int, default=100)
    t.add_argument("--cache", default="", help="folder for encoder outputs (about 1.5 MB per cluster)")
    t.set_defaults(run=train)
    g = sub.add_parser("generate")
    g.add_argument("--dataset", choices=D.DATASETS, default="newssumm")
    g.add_argument("--limit", type=int, default=200)
    g.add_argument("--batch", type=int, default=1)
    g.set_defaults(run=generate)
    for s in (t, g):
        s.add_argument("--plain", action="store_true", help="control: no CoheraText modules")
    a = p.parse_args()
    torch.manual_seed(SEED)
    a.run(a)


if __name__ == "__main__":
    main()
