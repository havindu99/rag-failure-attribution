"""Experiment 3 - score generations (faithfulness, context relevance, correctness, hallucination) and attribute failures.
usage: python scripts/05_evaluate_generation.py --model qwen1.5b --configs naive,hybrid_rerank,advanced"""
import sys, json, argparse, pathlib, math
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from rageval.corpus import load_documents, build_chunks
from rageval.qa import load_questions
from rageval.retrievers import CrossEncoderReranker, BM25Retriever
from rageval.judges import NLIJudge
from rageval import evaluate as E
from rageval.generators import ABSTAIN

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen1.5b"); ap.add_argument("--configs", default="naive,hybrid_rerank,advanced")
ap.add_argument("--k", type=int, default=4); ap.add_argument("--out-suffix", default="", help="e.g. _promptabl -> gen_eval_<model>_promptabl.csv"); ap.add_argument("--chunk", default="900,150")
a = ap.parse_args()
size, ov = map(int, a.chunk.split(","))
docs, qs = load_documents(), load_questions()
chunks = build_chunks(docs, size, ov); cmap = {c.chunk_id: c for c in chunks}
nli = NLIJudge()
ce = CrossEncoderReranker(BM25Retriever(chunks[:50]), depth=5)   # only used as a relevance judge (score_pairs)
from fastembed import TextEmbedding
emb = TextEmbedding("BAAI/bge-small-en-v1.5")
gdir = ROOT / "results" / "gen"

def load(cfg, mode, k=None):
    f = gdir / f"{a.model}__{cfg}__{mode}__k{a.k if k is None else k}.jsonl"
    return {json.loads(l)["qid"]: json.loads(l) for l in open(f, encoding="utf-8")} if f.exists() else {}

oracle = load("hybrid_rerank", "oracle", 4); empty = load("hybrid_rerank", "empty", 4)   # independent of K and of the prompt variant
all_rows = []
for cfg in a.configs.split(","):
    real = load(cfg, "real")
    if not real: print("no generations for", cfg); continue
    for q in qs:
        if q.id not in real: continue
        r = real[q.id]; ans = r["answer"]
        ctx_chunks = [cmap[i] for i in r["chunk_ids"]]
        # contexts shown to the LLM (conflict hint excluded - it is not evidence)
        ctx_txt = [f"{c.title}. {c.text}" for c in ctx_chunks]
        corr = E.answer_correctness(q, ans, emb)
        faith = E.faithfulness(nli, ans, ctx_txt)
        status, rinfo = E.status_from_ids(q, r["chunk_ids"], chunks)
        row = {"model": a.model, "config": cfg, "qid": q.id, "type": q.type, "answer": ans, "retr_status": status,
               "ctx_relevance": E.context_relevance(ce, q.question, ctx_chunks), **{f"retr_{k}": v for k, v in rinfo.items()},
               "top_score": max(r["scores"]) if r["scores"] else float("nan"), **corr,
               **{k: v for k, v in faith.items() if k not in ("unsupported", "contradicted")},
               "unsupported_claims": " || ".join(faith["unsupported"]), "contradicted_claims": " || ".join(faith["contradicted"]),
               "conflict_flag": bool(r.get("conflict", {}).get("any", False))}
        # error type + attribution
        row["gen_error"] = E.generation_error_type(q, ans, corr, faith)
        o = oracle.get(q.id); em = empty.get(q.id)
        if o is not None:
            oc = E.answer_correctness(q, o["answer"], None)
            row["oracle_answer"] = o["answer"]; row["oracle_correct"] = bool(oc["correct"])
            of = E.faithfulness(nli, o["answer"], [f"{cmap[i].title}. {cmap[i].text}" for i in o["chunk_ids"]]) if o["chunk_ids"] else {"faithfulness": float("nan")}
            row["oracle_faithfulness"] = of["faithfulness"]
        if em is not None:
            row["empty_abstains"] = bool(E.answer_correctness(q, em["answer"], None)["abstained"])
        if o is not None:
            row["attribution"] = E.attribute(q, bool(corr["correct"]), bool(row["oracle_correct"]), status,
                                             row.get("empty_abstains") if q.type == "unanswerable" else None)
        row["retr_failure_mode"] = ""
        all_rows.append(row)
    print(cfg, "scored", sum(1 for r in all_rows if r["config"] == cfg), flush=True)
df = pd.DataFrame(all_rows)
df["hallucinated_answer"] = df["hallucinated"].astype(bool) | ((df["type"] == "unanswerable") & (~df["abstained"]))
out = ROOT / "results" / f"gen_eval_{a.model}{a.out_suffix}.csv"; df.to_csv(out, index=False); print("saved", out)
