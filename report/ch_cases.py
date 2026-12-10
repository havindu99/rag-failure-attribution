import json, pathlib
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = [("ans-04", "retrieval"), ("par-03", "generation"), ("con-01", "generation_noise"), ("par-06", "both"), ("una-02", "retrieval_induced")]
WHY = {"retrieval": "Retrieval failure: the asked fact is not in the context, and the generator succeeds when given the gold evidence.",
       "generation": "Generation failure: the model fails even when handed only the gold evidence.",
       "generation_noise": "Context-noise failure: the model succeeds with gold evidence alone but fails among mixed passages.",
       "both": "Compound failure: retrieval missed part of the evidence and the generator also fails with oracle context.",
       "retrieval_induced": "Retrieval-induced hallucination: with an empty context the model abstains; the retrieved on-topic passages trigger an answer."}

def trunc(s, n): s = " ".join(str(s).split()); return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " ..."

def cases(r, S, F):
    from rageval.corpus import load_documents, build_chunks
    cid = {c.chunk_id: c for c in build_chunks(load_documents(), 900, 150)}
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data" / "qa.jsonl", encoding="utf-8")}
    df = pd.read_csv(ROOT / "results" / "gen_eval_qwen1.5b.csv"); h = df[df.config == "hybrid_rerank"].set_index("qid")
    runs = {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "results" / "gen" / "qwen1.5b__hybrid_rerank__real__k4.jsonl", encoding="utf-8")}
    r.h("Appendix D  Case Studies of Failures", 1)
    r.p("Five representative failures of the main pipeline, one for each attribution class, shown with the question, the gold answer, the retrieved context and the verdict of the counterfactual runs.", "j")
    for i, (q, cls) in enumerate(CASES, 1):
        qa, row, run = qs[q], h.loc[q], runs[q]
        r.h(f"D.{i}  {q} - {cls.replace('_', ' ')}", 2)
        r.table(["Field", "Content"], [["Question", qa["question"]], ["Gold answer", qa["gold_answer"]], ["Model answer (real context)", trunc(row["answer"], 300)],
            ["Model answer (oracle context)", trunc(row["oracle_answer"], 300)], ["Retrieved passages", "; ".join(run["chunk_ids"])],
            ["Top retrieved passage", trunc(cid[run["chunk_ids"][0]].text, 380) if run["chunk_ids"][0] in cid else "-"], ["Attribution", cls]], [3.6, 12.4], None, font=8.5, align_num=False)
        r.p(WHY[cls], "j")
