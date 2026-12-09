# Teacher: fine-tune on openly licensed labeled data (train.json), score the exam set after every epoch, keep the best epoch.
# The final test sets are not used here. python train_teacher.py microsoft/deberta-v3-large <tag> <lr>
import json, os, sys, math, random, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
BASE, TAG, LR = sys.argv[1], sys.argv[2], float(sys.argv[3]); BS, ML, EP, PAT = int(os.environ.get("BS", 16)), 256, int(os.environ.get("EP", 4)), 2
O = H + "/out_" + TAG; os.makedirs(O, exist_ok=True); torch.manual_seed(7); random.seed(7)
ex, tr, va = J("exam"), J("train"), J("val"); print("train", len(tr), flush=True)
tok = AutoTokenizer.from_pretrained(BASE)
m = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=3, id2label={0: "negative", 1: "neutral", 2: "positive"}, label2id={"negative": 0, "neutral": 1, "positive": 2}, dtype=torch.float32).cuda()
opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=.01)
steps = EP * math.ceil(len(tr) / BS); sch = get_linear_schedule_with_warmup(opt, int(.1 * steps), steps)
hist, best, bad, s = [], -1, 0, 0
for ep in range(1, EP + 1):
    m.train(); random.shuffle(tr); Ls = []
    for i in range(0, len(tr), BS):
        rows = tr[i:i+BS]; y = torch.tensor([r["label"] for r in rows], device="cuda")
        b = tok([r["text"] for r in rows], truncation=True, max_length=ML, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16): loss = torch.nn.functional.cross_entropy(m(**b).logits.float(), y, label_smoothing=.05)
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(); Ls.append(loss.item()); s += 1
        if s % 500 == 0: print(f"step {s}/{steps} loss {np.mean(Ls[-500:]):.4f}", flush=True)
    m.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16): ev = metr(ex, predict(m, tok, ex)); vv = metr(va, predict(m, tok, va))
    sc = exam_score(ev); hist.append({"epoch": ep, "exam": round(sc, 4), "per_set": ev, "own_val": vv})
    print(f"EPOCH {ep}: exam {sc:.4f} | " + " ".join(f"{k}:{ev[k]['macro_f1']}" for k in ev) + " | own val " + " ".join(f"{k}:{v['macro_f1']}" for k, v in vv.items()), flush=True)
    if sc > best: best, bad = sc, 0; m.save_pretrained(O + "/model"); tok.save_pretrained(O + "/model"); print("  best so far, saved", flush=True)
    else:
        bad += 1
        if bad >= PAT: print("  early stop: exam score is not improving", flush=True); break
json.dump(hist, open(O + "/rounds.json", "w"), indent=1, ensure_ascii=False); print("TRAINING-DONE", TAG, "best", round(best, 4), flush=True)
