"""Post-hoc verification layer: abstain when the answer contains a claim the NLI+grounding judge cannot support.
Simulated from stored judgements (no regeneration). Also combined with the confidence gate -> results/verification.json"""
import json, pathlib
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
TYPES = ["answerable", "partial", "unanswerable", "conflicting"]
df = pd.read_csv(ROOT / "results" / "gen_eval_qwen1.5b.csv"); G = json.load(open(ROOT / "results" / "gate_analysis.json", encoding="utf-8"))
tau = G["threshold"]; out = {"tau": tau, "configs": {}}

def apply(d, gate, verify):
    abst = d["abstained"].astype(bool).copy(); corr = d["correct"].astype(bool).copy()
    flag = pd.Series(False, index=d.index)
    if gate: flag |= d["top_score"] < tau
    if verify: flag |= d["hallucinated"].fillna(False).astype(bool) & ~d["abstained"].astype(bool)
    new = corr.copy()
    new[flag] = d["type"][flag] == "unanswerable"          # refusing is only right on unanswerable questions
    return new, flag

for cfg in ["naive", "hybrid_rerank", "advanced"]:
    d = df[df.config == cfg].reset_index(drop=True); r = {}
    for name, g, v in [("baseline", 0, 0), ("gate", 1, 0), ("verify", 0, 1), ("gate+verify", 1, 1)]:
        if g and cfg == "naive": continue   # tau is calibrated on reranker scores; the naive pipeline has no reranker
        new, flag = apply(d, g, v)
        r[name] = {"overall": float(new.mean()), "by_type": {t: float(new[d.type == t].mean()) for t in TYPES},
                   "refusal_rate_answerable": float(flag[d.type == "answerable"].mean()),
                   "refusal_rate_conflicting": float(flag[d.type == "conflicting"].mean())}
    out["configs"][cfg] = r
json.dump(out, open(ROOT / "results" / "verification.json", "w", encoding="utf-8"), indent=1)
for cfg, r in out["configs"].items(): print(cfg, {k: round(v["overall"], 3) for k, v in r.items()}, r.get("gate+verify", {}).get("by_type"))
