# Teacher soft labels (or the mean of several teachers) for the unlabeled pool, train and val. Saves data/soft_<tag>_<split>.npy.
# python soft_label.py <tag> <teacher_dir> [<teacher_dir> ...]
import sys, os, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
TAG, teachers = sys.argv[1], sys.argv[2:]
for name in ("pool", "train", "val"):
    rows = J(name); P = np.zeros((len(rows), 3), dtype=np.float32)
    for td in teachers:
        t = AutoTokenizer.from_pretrained(td); m = AutoModelForSequenceClassification.from_pretrained(td, dtype=torch.float32).cuda().eval()
        with torch.autocast("cuda", dtype=torch.bfloat16): P += predict(m, t, rows, ml=256, bs=128)
        del m; torch.cuda.empty_cache()
    P /= len(teachers); np.save(f"{D}/soft_{TAG}_{name}.npy", P)
    print(name, len(rows), "argmax distribution", np.bincount(P.argmax(1), minlength=3).tolist(), "confidence>0.9", round(float((P.max(1) > .9).mean()), 3), flush=True)
print("LABELS-DONE")
