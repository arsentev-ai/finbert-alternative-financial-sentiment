# Speed in texts/s on CPU and GPU: the same 1,000 test texts of varying length, max_length 256, batches of 32; CPU uses 8 threads.
import sys, os, time, json, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
from eval_models import load
out, models = sys.argv[1], sys.argv[2:]
import random; rows = J("final"); random.Random(1).shuffle(rows); texts = [r["text"] for r in rows[:1000]]
res = json.load(open(out)) if os.path.exists(out) else {}
torch.set_num_threads(8)
def run(t, m, dev, n, bs=32):
    with torch.no_grad():
        for i in range(0, n, bs):
            b = t(texts[i:i+bs], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev); m(**b)
for md in models:
    t, m = load(md); r = {"params_total": sum(p.numel() for p in m.parameters())}
    m.eval(); run(t, m, "cuda", 128); torch.cuda.synchronize(); a = time.time(); run(t, m, "cuda", 1000); torch.cuda.synchronize(); r["gpu_fp32_tps"] = round(1000 / (time.time() - a), 1)
    m = m.cpu().float(); run(t, m, "cpu", 64); a = time.time(); run(t, m, "cpu", 400); r["cpu8_tps"] = round(400 / (time.time() - a), 1)
    res[md] = r; print(md, r, flush=True); del m
    json.dump(res, open(out, "w"), indent=1)
print("SPEED-DONE")
