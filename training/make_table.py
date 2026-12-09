# Print the comparison table from results.json: size, speed, macro-F1 per test set.
import json, sys
R = json.load(open(sys.argv[1])); sp = R["speed"]; M = {**R["competitors"], **R["ours"]}
H = ["phrasebank", "fiqa", "sentfin", "finentity"]
print(f"{'model':44s} {'params,M':>7s} {'CPU t/s':>7s} {'GPU t/s':>7s} | {'FPB':>5s} {'FiQA':>5s} {'SEntF':>5s} {'FinEnt':>6s} | {'avg4':>5s} {'avg3*':>5s} | {'Kenp':>5s} {'NOS25':>5s} {'TWval':>5s} | {'syn1':>5s} {'syn2':>5s}")
rows = []
for m, v in M.items():
    f = v.get("final", {}); e = v.get("extra", {}); s = v.get("synth", {})
    if not f: continue
    a4 = sum(f[k]["macro_f1"] for k in H) / 4; a3 = sum(f[k]["macro_f1"] for k in ("phrasebank", "fiqa", "finentity")) / 3
    g = lambda d, k: f"{d[k]['macro_f1']:.3f}" if k in d else "  -  "
    rows.append((a4, f"{m[-44:]:44s} {v['params_total']/1e6:7.0f} {str(sp.get(m, {}).get('cpu8_tps', '-')):>7s} {str(sp.get(m, {}).get('gpu_fp32_tps', '-')):>7s} | " + " ".join(g(f, k) for k in H) + f" | {a4:.3f} {a3:.3f} | " + " ".join(g(e, k) for k in ("kenpache_en", "nosible_2025_llm", "twitter_valid_own")) + " | " + " ".join(g(s, k) for k in ("indep_synthetic_v1", "indep_synthetic_v2"))))
for _, r in sorted(rows, reverse=True): print(r)
