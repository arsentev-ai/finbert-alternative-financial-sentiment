"""Reproduce the benchmark table of Financial Sentiment (open MIT alternative to FinBERT).

Downloads the model from Hugging Face and the four human-labeled test sets, then prints
macro-F1, accuracy, per-class F1 (negative / neutral / positive) and expected calibration
error (ECE, 10 bins) per test set, the average of the four, and the confusion matrix of FinEntity.

    pip install -r requirements.txt
    python evaluate.py                                  # Financial Sentiment
    python evaluate.py --model ProsusAI/finbert         # FinBERT, for comparison
    python evaluate.py --revision 94f45e16a4fe3280c771e7d038ca4b00db128cc7   # pin a Hugging Face commit

All inputs are truncated at 512 tokens, as for the published numbers.
"""
import argparse
import json
import random
import re

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from sklearn.metrics import confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "arsentev-ai/finbert-alternative-financial-sentiment"
L = {"negative": 0, "neutral": 1, "positive": 2}  # internal order used for scoring only


def rows(texts, labels, src):
    return [{"text": re.sub(r"\s+", " ", str(t)).strip(), "label": int(l), "src": src}
            for t, l in zip(texts, labels) if isinstance(t, str) and len(t.strip()) > 3 and l == l]


def test_sets():
    """The same test splits as in the model card. None of them was used for training."""
    out = []
    fpb = load_dataset("atrost/financial_phrasebank", split="test").to_pandas()
    out += rows(fpb.sentence, fpb.label, "Financial PhraseBank")  # 0 negative, 1 neutral, 2 positive
    fq = load_dataset("ChanceFocus/flare-fiqasa", split="test").to_pandas()
    out += rows(fq.text, fq.answer.map(L), "FiQA")
    sf = load_dataset("tasksource/sentfin", split="test").to_pandas()
    g = sf.groupby("sentence1").labels.agg(lambda s: sorted(set(s)))
    g = g[g.map(len) == 1].map(lambda s: L[s[0]])  # sentences whose entities all share one label
    out += rows(g.index, g.values, "SEntFiN")
    fe = json.load(open(hf_hub_download("yixuantt/FinEntity", "FinEntity.json", repo_type="dataset")))
    fer = []
    for x in fe:
        ls = {a["label"].lower() for a in x["annotations"]}
        if len(ls) == 1:
            fer.append((x["content"], L[ls.pop()]))
    random.Random(5).shuffle(fer)
    half = fer[len(fer) // 2:]  # held-out half; the first half was used only for model selection
    out += rows([t for t, _ in half], [l for _, l in half], "FinEntity")
    return out


@torch.no_grad()
def predict(model, tok, texts, dev, max_length=512, bs=64):
    names = {"neg": 0, "negative": 0, "neutral": 1, "neu": 1, "pos": 2, "positive": 2}
    col = {int(i): names[v.lower()] for i, v in model.config.id2label.items()}
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    probs = np.zeros((len(texts), 3), dtype=np.float32)
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        b = tok([texts[j] for j in idx], truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(dev)
        p = torch.softmax(model(**b).logits.float(), -1).cpu().numpy()
        for k, c in col.items():
            probs[idx, c] += p[:, k]
    return probs


def ece(probs, y, bins=10):
    """Expected calibration error of the top label: 0 means the confidence matches the hit rate."""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=None, help="Hugging Face commit of the model (default: latest)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, revision=a.revision).to(dev).eval()
    data = test_sets()
    probs = predict(model, tok, [r["text"] for r in data], dev)
    pred = probs.argmax(1)
    f1s, accs = [], []
    print(f"{a.model}  ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters)")
    for src in ("Financial PhraseBank", "FiQA", "SEntFiN", "FinEntity"):
        idx = [i for i, r in enumerate(data) if r["src"] == src]
        y = np.array([data[i]["label"] for i in idx])
        p = pred[idx]
        f1 = f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0)
        pc = f1_score(y, p, average=None, labels=[0, 1, 2], zero_division=0)
        f1s.append(f1)
        accs.append((y == p).mean())
        print(f"{src:21} n={len(idx):5}  macro-F1 {f1:.3f}  accuracy {accs[-1]:.3f}  "
              f"F1 neg/neu/pos {pc[0]:.3f}/{pc[1]:.3f}/{pc[2]:.3f}  ECE {ece(probs[idx], y):.3f}")
        if src == "FinEntity":
            cm = confusion_matrix(y, p, labels=[0, 1, 2])
    print(f"{'Average':21}          macro-F1 {np.mean(f1s):.3f}  accuracy {np.mean(accs):.3f}")
    print("FinEntity confusion matrix (rows: true negative/neutral/positive, columns: predicted):")
    for name, r in zip(("negative", "neutral", "positive"), cm):
        print(f"  {name:9} " + " ".join(f"{v:5d}" for v in r))


if __name__ == "__main__":
    main()
