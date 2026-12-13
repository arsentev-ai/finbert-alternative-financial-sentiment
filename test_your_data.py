"""Test Financial Sentiment on your own labeled data, side by side with ProsusAI/finbert.

Input: a CSV file with two columns, `text` and `label` (positive / negative / neutral).
Output for each model: macro-F1, accuracy, per-class precision / recall / F1 and the confusion matrix.
Everything runs locally; your texts are not sent anywhere.

    pip install -r requirements.txt
    python test_your_data.py my_labeled_texts.csv
    python test_your_data.py my_labeled_texts.csv --models arsentev-ai/finbert-alternative-financial-sentiment
    python test_your_data.py my_labeled_texts.csv --errors errors.csv   # rows where the first model is wrong
"""
import argparse
import csv

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS = ["arsentev-ai/finbert-alternative-financial-sentiment", "ProsusAI/finbert"]
NAMES = ["negative", "neutral", "positive"]
ALIASES = {"negative": 0, "neg": 0, "neutral": 1, "neu": 1, "positive": 2, "pos": 2}


def read_csv(path, text_col, label_col):
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            label = str(row[label_col]).strip().lower()
            if label not in ALIASES:
                raise SystemExit(f"line {i}: unknown label {row[label_col]!r}; use positive / negative / neutral")
            texts.append(str(row[text_col]))
            labels.append(ALIASES[label])
    return texts, np.array(labels)


@torch.no_grad()
def predict(name, texts, max_length, batch_size, dev):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(dev).eval()
    col = {int(i): ALIASES[v.lower()] for i, v in model.config.id2label.items()}  # works for any label order
    probs = np.zeros((len(texts), 3), dtype=np.float32)
    for i in range(0, len(texts), batch_size):
        b = tok(texts[i:i + batch_size], truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(dev)
        p = torch.softmax(model(**b).logits.float(), -1).cpu().numpy()
        for k, c in col.items():
            probs[i:i + batch_size, c] += p[:, k]
    return probs


def report(name, y, pred):
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    print(f"\n{name}")
    print(f"  macro-F1 {f1_score(y, pred, average='macro', labels=[0, 1, 2], zero_division=0):.3f}   "
          f"accuracy {(y == pred).mean():.3f}   n={len(y)}")
    print(f"  {'class':9} {'precision':>9} {'recall':>7} {'F1':>6} {'n':>6}")
    for k in range(3):
        print(f"  {NAMES[k]:9} {prec[k]:9.3f} {rec[k]:7.3f} {f1[k]:6.3f} {sup[k]:6d}")
    print("  confusion matrix (rows: true, columns: predicted negative / neutral / positive)")
    for k, r in enumerate(confusion_matrix(y, pred, labels=[0, 1, 2])):
        print(f"  {NAMES[k]:9} " + " ".join(f"{v:6d}" for v in r))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--errors", help="write the rows the first model gets wrong to this CSV")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    texts, y = read_csv(a.csv, a.text_col, a.label_col)
    first = None
    for name in a.models:
        probs = predict(name, texts, a.max_length, a.batch_size, dev)
        report(name, y, probs.argmax(1))
        first = probs if first is None else first
    if a.errors:
        with open(a.errors, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["text", "label", "predicted", "score"])
            for t, yt, p in zip(texts, y, first):
                if p.argmax() != yt:
                    w.writerow([t, NAMES[yt], NAMES[p.argmax()], f"{p.max():.3f}"])
        print(f"\nrows where {a.models[0]} is wrong: {a.errors}")


if __name__ == "__main__":
    main()
