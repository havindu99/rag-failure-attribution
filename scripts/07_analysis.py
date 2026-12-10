"""Aggregate statistics, confidence intervals, significance tests, gate calibration -> results/summary.json"""
import sys, json, pathlib, math
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen1.5b"
df = pd.read_csv(ROOT / "results" / f"gen_eval_{MODEL}.csv")
TYPES = ["answerable", "partial", "unanswerable", "conflicting"]
rng = np.random.default_rng(0)

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)

def boot(x, B=2000):
    x = np.asarray([v for v in x if not pd.isna(v)], float)
    if len(x) == 0: return (float("nan"),) * 2
    m = [rng.choice(x, len(x)).mean() for _ in range(B)]; return tuple(np.percentile(m, [2.5, 97.5]))

S = {"model": MODEL, "configs": {}}
for cfg, g in df.groupby("config"):
    c = {"overall": {}, "by_type": {}}
    def block(d):
        k, n = int(d["correct"].sum()), len(d); lo, hi = wilson(k, n)
        return {"n": n, "correct": k / n, "correct_ci": [lo, hi],
                "faithfulness": d["faithfulness"].mean(), "faithfulness_ci": list(boot(d["faithfulness"])),
                "faithfulness_nli": d["faithfulness_nli"].mean(), "faithfulness_lex": d["faithfulness_lex"].mean(),
                "ctx_relevance": d["ctx_relevance"].mean(), "hallucination": d["hallucinated_answer"].mean(),
                "hallucination_ci": list(wilson(int(d["hallucinated_answer"].sum()), n)),
                "abstain_rate": d["abstained"].mean(), "token_f1": d["token_f1"].mean(), "sem_sim": d["sem_sim"].mean() if "sem_sim" in d else float("nan"),
                "claims_per_answer": d["n_claims"].mean()}
    c["overall"] = block(g)
    for t in TYPES: c["by_type"][t] = block(g[g.type == t])
    # extra by-type fields
    p = g[g.type == "partial"]; c["by_type"]["partial"].update({"part_correct": p["part_correct"].mean(), "gap_acknowledged": p["gap_acknowledged"].mean()})
    k = g[g.type == "conflicting"]
    c["by_type"]["conflicting"].update({"current_value": k["current_value"].mean(), "stale_value": k["stale_value"].mean(), "mentions_both": k["mentions_both"].mean(),
                                        "conflict_flagged": k["conflict_flagged"].mean(), "correct_strict": k["correct_strict"].mean()})
    if "attribution" in g:
        c["attribution"] = {t: g[g.type == t]["attribution"].value_counts().to_dict() for t in TYPES}
        c["attribution"]["all"] = g["attribution"].value_counts().to_dict()
        c["oracle_correct"] = {t: float(g[g.type == t]["oracle_correct"].mean()) for t in TYPES}; c["oracle_correct"]["all"] = float(g["oracle_correct"].mean())
        c["gen_errors"] = g[~g.correct.astype(bool)]["gen_error"].value_counts().to_dict()
        c["retr_status"] = {t: g[g.type == t]["retr_status"].value_counts().to_dict() for t in TYPES if t != "unanswerable"}
    S["configs"][cfg] = c

# paired sign tests between configs (per-question correctness)
piv = df.pivot(index="qid", columns="config", values="correct").astype(float)
S["paired"] = {}
cf = list(piv.columns)
for i in range(len(cf)):
    for j in range(i + 1, len(cf)):
        a, b = piv[cf[i]], piv[cf[j]]; m = a.notna() & b.notna()
        w1 = int(((a[m] == 1) & (b[m] == 0)).sum()); w2 = int(((a[m] == 0) & (b[m] == 1)).sum())
        pv = stats.binomtest(w1, w1 + w2, .5).pvalue if w1 + w2 else 1.0
        S["paired"][f"{cf[i]} vs {cf[j]}"] = {"only_first": w1, "only_second": w2, "p": pv}

# ---- confidence gate (on the main config)
main = "hybrid_rerank" if "hybrid_rerank" in df.config.values else df.config.iloc[0]
g = df[df.config == main].copy(); g["is_unans"] = (g.type == "unanswerable").astype(int)
auroc = roc_auc_score(g.is_unans, -g.top_score)
def bal_acc(d, thr):
    pred_unans = d.top_score < thr
    tpr = (pred_unans & (d.is_unans == 1)).sum() / max((d.is_unans == 1).sum(), 1)
    tnr = ((~pred_unans) & (d.is_unans == 0)).sum() / max((d.is_unans == 0).sum(), 1)
    return (tpr + tnr) / 2
idx = rng.permutation(len(g)); dev_mask = np.zeros(len(g), bool)
for t in TYPES:    # stratified 50/50 split
    ids = [i for i in idx if g.iloc[i].type == t]; dev_mask[ids[: len(ids) // 2]] = True
dev, test = g[dev_mask], g[~dev_mask]
grid = np.linspace(g.top_score.min(), g.top_score.max(), 80)
accs = [bal_acc(dev, t) for t in grid]; thr = float(grid[int(np.argmax(accs))])
def gated(d, thr):
    d = d.copy(); gate = d.top_score < thr
    d["gated_correct"] = np.where(gate, d.type == "unanswerable", d.correct.astype(bool))
    return d
gt = gated(test, thr); ga = gated(g, thr)
S["gate"] = {"auroc": auroc, "threshold": thr, "dev_bal_acc": float(max(accs)), "test_bal_acc": float(bal_acc(test, thr)),
             "test_by_type_before": {t: float(test[test.type == t].correct.mean()) for t in TYPES},
             "test_by_type_after": {t: float(gt[gt.type == t].gated_correct.mean()) for t in TYPES},
             "test_overall_before": float(test.correct.mean()), "test_overall_after": float(gt.gated_correct.mean()),
             "all_overall_after": float(ga.gated_correct.mean()), "n_dev": int(len(dev)), "n_test": int(len(test)),
             "gate_rate_by_type_test": {t: float((test[test.type == t].top_score < thr).mean()) for t in TYPES}}
json.dump({"ans": g[g.is_unans == 0].top_score.tolist(), "unans": g[g.is_unans == 1].top_score.tolist(), "threshold": thr, "auroc": auroc,
           "thr_grid": grid.tolist(), "bal_acc": accs}, open(ROOT / "results" / "gate_analysis.json", "w", encoding="utf-8"))
json.dump(S, open(ROOT / "results" / f"summary_{MODEL}.json", "w", encoding="utf-8"), indent=1, default=float)
print(json.dumps(S["gate"], indent=1)); print("saved summary")
