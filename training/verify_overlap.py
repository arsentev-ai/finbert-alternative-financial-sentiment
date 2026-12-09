# Leakage check: overlaps of the training data (train + val + pool) with every evaluation set (exam, final, extra, synth,
# plus the Financial PhraseBank and SEntFiN train splits), exact and near-duplicate (MinHash, 3-gram Jaccard >= 0.7). Must be 0.
# Run from WORK_DIR; raw/ holds the downloaded Financial PhraseBank and SEntFiN parquet files.
import json, re, hashlib, sys, glob, pandas as pd
from datasketch import MinHash, MinHashLSH
def norm(t): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(t).lower())).strip()
def h(t): return hashlib.md5(norm(t).encode()).hexdigest()
def mh(t):
    w = norm(t).split(); m = MinHash(num_perm=64)
    for s in {" ".join(w[i:i+3]) for i in range(max(1, len(w) - 2))}: m.update(s.encode())
    return m
ev = [r["text"] for n in ("exam", "final", "extra", "synth") for r in json.load(open(f"data/{n}.json"))]
ev += list(pd.read_parquet(glob.glob("raw/fpb/data/train-*.parquet")[0]).sentence.astype(str)) + list(pd.read_parquet("raw/sentfin/data/train-00000-of-00001.parquet").sentence1.astype(str))
eh = {h(t) for t in ev}; lsh = MinHashLSH(threshold=0.7, num_perm=64)
for i, t in enumerate(ev):
    if len(norm(t).split()) >= 4: lsh.insert(str(i), mh(t))
for n in ("train", "val", "pool"):
    d = json.load(open(f"data/{n}.json")); ex = sum(h(r["text"]) in eh for r in d); nd = sum(1 for r in d if len(norm(r["text"]).split()) >= 4 and lsh.query(mh(r["text"])))
    print(n, len(d), "exact", ex, "near-duplicate", nd, flush=True)
