"""Sentiment of a document longer than 512 tokens (a report, a filing, an article).

The model reads at most 512 tokens at a time and was trained on sentences and short paragraphs.
This script splits the document into paragraphs (blank lines), cuts any paragraph longer than
512 tokens into overlapping 512-token chunks, scores every part, and averages the probabilities
weighted by part length. It prints the label of every part and of the whole document.

    python examples/long_document.py examples/sample_report.txt
"""
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "arsentev-ai/finbert-alternative-financial-sentiment"


@torch.no_grad()
def document_sentiment(text, tok, model, max_length=512, stride=64, batch_size=16):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    enc = tok(paragraphs, truncation=True, max_length=max_length, stride=stride,
              return_overflowing_tokens=True, padding=True, return_tensors="pt")
    enc.pop("overflow_to_sample_mapping", None)
    probs = torch.cat([torch.softmax(model(**{k: v[i:i + batch_size] for k, v in enc.items()}).logits, -1)
                       for i in range(0, len(enc["input_ids"]), batch_size)])
    weights = enc["attention_mask"].sum(1, keepdim=True).float()
    doc = (probs * weights).sum(0) / weights.sum()          # length-weighted mean
    labels = model.config.id2label
    parts = [(labels[int(p.argmax())], float(p.max()), int(w)) for p, w in zip(probs, weights)]
    return labels[int(doc.argmax())], {labels[i]: round(float(v), 3) for i, v in enumerate(doc)}, parts


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    text = open(sys.argv[1], encoding="utf-8").read()
    label, scores, parts = document_sentiment(text, tok, model)
    print(f"{len(tok(text)['input_ids'])} tokens, {len(parts)} parts")
    for i, (l, s, n) in enumerate(parts, 1):
        print(f"  part {i:2}: {l:8} {s:.3f}  ({n} tokens)")
    print(f"document: {label}  {scores}")
