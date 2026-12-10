"""Prompt-variant and K-sweep ablations on the 40-question subset -> results/ablations.json
Run after:  04_generate.py --prompt strict|fewshot --subset 10  and  04_generate.py --k 2|8 --subset 10, then
  05_evaluate_generation.py --configs hybrid_rerank+strict,hybrid_rerank+fewshot --out-suffix _promptabl
  05_evaluate_generation.py --k 2 --configs hybrid_rerank --out-suffix _k2   (same for k 8)"""
import json, pathlib
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; R = ROOT / "results"
TYPES = ["answerable", "partial", "unanswerable", "conflicting"]
base = pd.read_csv(R / "gen_eval_qwen1.5b.csv"); base = base[base.config == "hybrid_rerank"]

def summarize(d):
    o = {"n": len(d), "correct": float(d.correct.mean()), "abstain_rate": float(d.abstained.mean()),
         "hallucination": float(d.hallucinated_answer.mean()), "faithfulness": float(d.faithfulness.mean()),
         "ctx_relevance": float(d.ctx_relevance.mean()), "by_type": {t: float(d[d.type == t].correct.mean()) for t in TYPES}}
    p = d[d.type == "partial"]; o["gap_acknowledged"] = float(p.gap_acknowledged.mean()); o["part_correct"] = float(p.part_correct.mean())
    o["retrieval_complete"] = float((d.retr_status == "full").mean()) if "retr_status" in d else None
    return o

out = {"prompt": {}, "k": {}}
pa = pd.read_csv(R / "gen_eval_qwen1.5b_promptabl.csv"); ids = set(pa.qid)
out["prompt"]["base"] = summarize(base[base.qid.isin(ids)])
for cfg, g in pa.groupby("config"): out["prompt"][cfg.split("+")[-1]] = summarize(g)
out["k"]["4"] = summarize(base[base.qid.isin(ids)])
for k in (2, 8):
    f = R / f"gen_eval_qwen1.5b_k{k}.csv"
    if f.exists(): out["k"][str(k)] = summarize(pd.read_csv(f))
json.dump(out, open(R / "ablations.json", "w", encoding="utf-8"), indent=1)
for part in out:
    for k, v in out[part].items(): print(part, k, {a: round(b, 2) for a, b in v.items() if isinstance(b, float)}, {t: round(x, 2) for t, x in v["by_type"].items()})
