# Evaluate models on the same sets: python eval_models.py out.json final,extra model1 [model2 ...]
import json, os, sys, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
def load(md):
    if "finbert-tone" in md:
        from transformers import BertTokenizer, BertForSequenceClassification, BertConfig
        c = BertConfig.from_pretrained(md); c.id2label = {0: "neutral", 1: "positive", 2: "negative"}
        return BertTokenizer.from_pretrained(md), BertForSequenceClassification.from_pretrained(md, config=c, dtype=torch.float32).cuda().eval()
    return AutoTokenizer.from_pretrained(md), AutoModelForSequenceClassification.from_pretrained(md, dtype=torch.float32).cuda().eval()
if __name__ == "__main__":
    out, which, models = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
    res = json.load(open(out)) if os.path.exists(out) else {}
    for md in models:
        t, m = load(md); res.setdefault(md, {})
        res[md]["params_total"] = sum(p.numel() for p in m.parameters())
        for sn in which:
            rows = J(sn); res[md][sn] = metr(rows, predict(m, t, rows))
        del m; torch.cuda.empty_cache(); print(md, "done", flush=True)
        json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    print("EVAL-DONE")
