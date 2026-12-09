# Student: distill the teacher's soft labels on a pool of real texts plus the labeled data (KL + CE mix). Exam after every epoch.
# python distill.py microsoft/deberta-v3-xsmall <tag> <lr> <soft_tag>
import json, os, sys, math, random, numpy as np, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
BASE, TAG, LR, SOFT = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
BS, ML, EP, PAT, T, A = int(os.environ.get("BS", 32)), 128, int(os.environ.get("EP", 4)), 2, float(os.environ.get("TEMP", 2)), float(os.environ.get("ALPHA", .7))
O = H + "/out_" + TAG; os.makedirs(O, exist_ok=True); torch.manual_seed(7); random.seed(7)
ex, va = J("exam"), J("val")
pool, tr = J("pool"), J("train"); Pp, Pt = np.load(f"{D}/soft_{SOFT}_pool.npy"), np.load(f"{D}/soft_{SOFT}_train.npy")
data = [(r["text"], Pp[i], -1) for i, r in enumerate(pool)] + [(r["text"], Pt[i], r["label"]) for i, r in enumerate(tr)]
print("student", BASE, "examples", len(data), flush=True)
tok = AutoTokenizer.from_pretrained(BASE)
m = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=3, id2label={0: "negative", 1: "neutral", 2: "positive"}, label2id={"negative": 0, "neutral": 1, "positive": 2}, dtype=torch.float32).cuda()
print("parameters", sum(p.numel() for p in m.parameters()), flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=.01)
steps = EP * math.ceil(len(data) / BS); sch = get_linear_schedule_with_warmup(opt, int(.06 * steps), steps)
hist, best, bad, s = [], -1, 0, 0
for ep in range(1, EP + 1):
    m.train(); random.shuffle(data); Ls = []
    for i in range(0, len(data), BS):
        rows = data[i:i+BS]
        q = torch.tensor(np.stack([r[1] for r in rows]), device="cuda"); y = torch.tensor([r[2] for r in rows], device="cuda")
        b = tok([r[0] for r in rows], truncation=True, max_length=ML, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16): lg = m(**b).logits.float()
        qt = F.softmax(torch.log(q.clamp_min(1e-6)) / T, -1)
        loss = F.kl_div(F.log_softmax(lg / T, -1), qt, reduction="batchmean") * T * T
        lab = y >= 0
        if lab.any(): loss = A * loss + (1 - A) * F.cross_entropy(lg[lab], y[lab], label_smoothing=.05) * lab.float().mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(); Ls.append(loss.item()); s += 1
        if s % 2000 == 0: print(f"step {s}/{steps} loss {np.mean(Ls[-2000:]):.4f}", flush=True)
    m.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16): ev = metr(ex, predict(m, tok, ex)); vv = metr(va, predict(m, tok, va))
    sc = exam_score(ev); hist.append({"epoch": ep, "exam": round(sc, 4), "per_set": ev, "own_val": vv})
    print(f"EPOCH {ep}: exam {sc:.4f} | " + " ".join(f"{k}:{ev[k]['macro_f1']}" for k in ev) + " | own val " + " ".join(f"{k}:{v['macro_f1']}" for k, v in vv.items()), flush=True)
    if sc > best: best, bad = sc, 0; m.save_pretrained(O + "/model"); tok.save_pretrained(O + "/model"); print("  best so far, saved", flush=True)
    else:
        bad += 1
        if bad >= PAT: print("  early stop: exam score is not improving", flush=True); break
json.dump(hist, open(O + "/rounds.json", "w"), indent=1, ensure_ascii=False); print("TRAINING-DONE", TAG, "best", round(best, 4), flush=True)
