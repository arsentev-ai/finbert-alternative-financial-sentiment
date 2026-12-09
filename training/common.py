# Shared helpers for training and evaluation. Internal label order: 0 negative, 1 neutral, 2 positive.
# WORK_DIR (default: current directory) must contain data/{train,val,pool,exam,final,...}.json.
import json, os, numpy as np, torch
from sklearn.metrics import f1_score, confusion_matrix
H = os.path.abspath(os.environ.get("WORK_DIR", ".")); D = H + "/data"
NAMES = {"negative": 0, "neg": 0, "bearish": 0, "neutral": 1, "neu": 1, "positive": 2, "pos": 2, "bullish": 2}
EXAM_SRC = ["phrasebank", "fiqa", "sentfin", "finentity"]
def J(n): return json.load(open(f"{D}/{n}.json"))
def label_map(m):
    return {int(i): NAMES[v.lower()] for i, v in m.config.id2label.items()}
@torch.no_grad()
def predict(m, t, rows, ml=512, bs=64, lm=None, dev="cuda"):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"])); out = np.zeros((len(rows), 3), dtype=np.float32)
    lm = lm or label_map(m)
    for i in range(0, len(order), bs):
        idx = order[i:i+bs]
        b = t([rows[j]["text"] for j in idx], truncation=True, max_length=ml, padding=True, return_tensors="pt").to(dev)
        p = torch.softmax(m(**b).logits.float(), -1).cpu().numpy()
        for k, c in lm.items(): out[idx, c] += p[:, k]
    return out
def metr(rows, P):
    g = {}
    for i, r in enumerate(rows): g.setdefault(r["src"], []).append(i)
    res = {}
    for k, idx in sorted(g.items()):
        y = np.array([rows[i]["label"] for i in idx]); p = P[idx].argmax(1)
        res[k] = {"n": len(idx), "macro_f1": round(f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0), 4), "acc": round(float((y == p).mean()), 4),
                  "recall_neg_neu_pos": [round(float((p[y == c] == c).mean()), 3) if (y == c).any() else None for c in range(3)],
                  "cm": confusion_matrix(y, p, labels=[0, 1, 2]).tolist()}
    return res
def exam_score(res): return float(np.mean([res[k]["macro_f1"] for k in EXAM_SRC if k in res]))
