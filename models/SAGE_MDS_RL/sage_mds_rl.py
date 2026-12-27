"""SAGE-MDS RL, selector v1: an RL article selector followed by Flan-T5-base.

This is the version that was run on the full test sets. The later three-agent version was not run on them.

The selector scores each article from its TF-IDF words and keeps or drops it. It is trained with
REINFORCE; the reward is the ROUGE-L F1 of the kept articles against the human summary.

  python models/SAGE_MDS_RL/sage_mds_rl.py train                              writes outputs/sage_selector_v1/policy.npz
  python models/SAGE_MDS_RL/sage_mds_rl.py --dataset newssumm --limit 0       writes the summaries, with policy.npz from this folder
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import data as D  # noqa: E402
from core.pretrained import encode_flat, run  # noqa: E402

NAME = "SAGE-MDS RL"
CHECKPOINT = "google/flan-t5-base"
MAX_INPUT = 1024
POLICY = D.OUTPUT / "sage_selector_v1" / "policy.npz"


def train() -> None:
    import torch
    from rouge_score import rouge_scorer
    from sklearn.feature_extraction.text import TfidfVectorizer
    rows = D.load_examples("newssumm", "train")
    torch.manual_seed(D.SEED)
    vec = TfidfVectorizer(max_features=2048, stop_words="english", dtype=np.float32)
    vec.fit(a for e in rows for a in e["articles"])
    layer = torch.nn.Linear(len(vec.vocabulary_), 1)
    opt = torch.optim.Adam(layer.parameters(), lr=0.01)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    baseline, recent = 0.0, []
    for step, e in enumerate(rows, 1):
        prob = torch.sigmoid(layer(torch.from_numpy(vec.transform(e["articles"]).toarray())).squeeze(-1))
        dist = torch.distributions.Bernoulli(prob)
        act = dist.sample()
        kept = [a for a, k in zip(e["articles"], act.tolist()) if k >= 0.5] or e["articles"][:1]
        reward = max(scorer.score(r, "\n\n".join(kept))["rougeL"].fmeasure for r in e["references"])
        loss = -(dist.log_prob(act).sum() * (reward - baseline))
        opt.zero_grad(); loss.backward(); opt.step()
        baseline = 0.9 * baseline + 0.1 * reward
        recent.append(reward)
        if step % 1000 == 0:
            print(f"{step}/{len(rows)} mean reward {np.mean(recent[-1000:]):.4f}", flush=True)
    POLICY.parent.mkdir(parents=True, exist_ok=True)
    np.savez(POLICY, vocab=np.array(sorted(vec.vocabulary_, key=vec.vocabulary_.get)), idf=vec.idf_,
             weight=layer.weight.detach().numpy()[0], bias=layer.bias.detach().numpy())


def make_selector():
    from sklearn.feature_extraction.text import TfidfVectorizer
    p = np.load(Path(__file__).with_name("policy.npz"))
    vec = TfidfVectorizer(vocabulary=p["vocab"].tolist(), stop_words="english", dtype=np.float32)
    vec.idf_ = p["idf"]

    def select(articles: list[str]) -> list[str]:
        scores = vec.transform(articles) @ p["weight"] + p["bias"][0]
        return [a for a, z in zip(articles, scores) if z >= 0] or articles[:1]
    return select


def encode(tok, articles):
    return encode_flat(tok, articles, MAX_INPUT, prefix="summarize: ")


if __name__ == "__main__":
    if sys.argv[1:2] == ["train"]:
        train()
    else:
        run(NAME, CHECKPOINT, encode, select=make_selector())
