"""Validate the automatic judges against manual labels (hybrid_rerank generations, qwen1.5b).
Manual labels were produced by reading every answer of the main configuration (100 answers) next to the gold answer.
 (1) correctness audit: the PRE-AUDIT run (results/gen_eval_qwen1.5b_PREAUDIT.csv) vs the human verdict
 (2) hallucination-detection audit: for partial/unanswerable questions the value asked for in the missing half
     cannot be supported by ANY passage, so an answer that asserts one is a hallucination by construction.
Outputs results/judge_validation.json"""
import json, pathlib, sys
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
pre = pd.read_csv(ROOT / "results" / "gen_eval_qwen1.5b_PREAUDIT.csv"); pre = pre[pre.config == "hybrid_rerank"]
# human verdicts differ from the pre-audit automatic label in exactly these answers:
HUMAN_OVERRIDE = {"ans-02": True,   # '1.448 atm' = 146.7 kPa (1.45 atm): equivalent value, alias list too narrow
                  "par-16": True,   # 'not explicitly mentioned in the passages' = a correct gap statement, regex missed the adverb
                  "una-24": True}   # 'not explicitly stated in the provided passages' = a correct abstention
pre = pre.assign(human=[HUMAN_OVERRIDE.get(q, bool(c)) for q, c in zip(pre.qid, pre.correct)])
agree = float((pre.human == pre.correct.astype(bool)).mean())
by = {t: float((g.human == g.correct.astype(bool)).mean()) for t, g in pre.groupby("type")}
pre[["qid", "type", "correct", "human", "answer"]].to_csv(ROOT / "results" / "manual_audit_correctness.csv", index=False)
# --- hallucination ground truth (answers asserting a value for the unsupported half)
new = pd.read_csv(ROOT / "results" / "gen_eval_qwen1.5b.csv"); new = new[new.config == "hybrid_rerank"].set_index("qid")
HALL_PARTIAL = {"par-01", "par-03", "par-04", "par-05", "par-06", "par-07", "par-10", "par-11", "par-12", "par-13", "par-14", "par-15",
                "par-17", "par-18", "par-19", "par-20", "par-21", "par-22", "par-23", "par-24", "par-25"}
CLEAN_PARTIAL = {"par-02", "par-08", "par-09", "par-16"}
UNANS_ANSWERED = {"una-02", "una-03", "una-06", "una-10", "una-12", "una-14", "una-15", "una-18", "una-19", "una-22"}
pos = sorted(HALL_PARTIAL | UNANS_ANSWERED)
# negatives: answers that are fully supported - clean partial answers + correct answerable answers whose evidence was retrieved
# (ans-25 is excluded: it adds an invented time-of-day, i.e. it IS a true hallucination inside a correct answer)
neg = sorted(CLEAN_PARTIAL | {q for q, r in new.iterrows() if r.type == "answerable" and bool(r.correct) and r.retr_status == "full" and q != "ans-25"})
def rate(ids, col):
    v = new.loc[ids, col]; return float((v < 1.0).sum() / max(v.notna().sum(), 1)) if col != "none" else 0.0
out = {"correctness_agreement": agree, "correctness_agreement_by_type": by, "n_audited": int(len(pre)),
       "disagreements": [{"qid": q, "reason": r} for q, r in [("ans-02", "alias list too narrow (1.448 atm)"), ("par-16", "regex missed 'not explicitly mentioned'"), ("una-24", "regex missed 'not explicitly stated'")]],
       "halluc_truth_pos": len(pos), "halluc_truth_neg": len(neg)}
for name, col in [("nli_only", "faithfulness_nli"), ("lexical_only", "faithfulness_lex"), ("nli_and_entity_grounding", "faithfulness")]:
    # a hallucination is *detected* when the answer has at least one unsupported claim (faithfulness < 1)
    det = [bool(new.loc[i, col] < 1.0) if pd.notna(new.loc[i, col]) else False for i in pos]
    fa = [bool(new.loc[i, col] < 1.0) if pd.notna(new.loc[i, col]) else False for i in neg]
    out[name] = {"recall": sum(det) / len(pos), "false_alarm_rate": (sum(fa) / len(neg)) if neg else None}
json.dump(out, open(ROOT / "results" / "judge_validation.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(out, indent=1))
