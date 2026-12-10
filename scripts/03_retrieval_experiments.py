"""Experiment 1 - retrieval-only evaluation of every retriever x chunking configuration.
Writes results/retrieval_per_question.csv, results/retrieval_summary.csv, results/retrieval_runs.json."""
import sys, json, time, pathlib, itertools
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from rageval.corpus import load_documents, build_chunks
from rageval.qa import load_questions
from rageval.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, CrossEncoderReranker
from rageval.evaluate import evaluate_retrieval

CHUNKINGS = {"c900": (900, 150), "c400": (400, 60)}
docs, qs = load_documents(), load_questions()
rows, runs = [], {}
reranker_model = None
for cname, (size, ov) in CHUNKINGS.items():
    chunks = build_chunks(docs, size, ov)
    print(f"[{cname}] {len(chunks)} chunks", flush=True)
    t = time.time()
    bm25 = BM25Retriever(chunks); dense = DenseRetriever(chunks, tag=cname); hyb = HybridRetriever(bm25, dense)
    print(f"   indexes built in {time.time()-t:.0f}s", flush=True)
    systems = {"bm25": bm25, "dense": dense, "hybrid": hyb}
    # full reranker grid only on the main chunking (cross-encoder scoring is the slow part on 2 CPU cores)
    for base in (("bm25", "dense", "hybrid") if cname == "c900" else ("hybrid",)):
        rr = CrossEncoderReranker(systems[base], depth=30)
        systems[f"{base}+rerank"] = rr
    for sname, r in systems.items():
        t = time.time()
        for q in qs:
            if "rerank" in sname and cname != "c900" and q.type == "unanswerable":
                continue
            hits = r.retrieve(q.question, 10)
            ranked = [chunks[i] for i, _ in hits]
            m = evaluate_retrieval(q, ranked, chunks)
            rows.append({"chunking": cname, "system": sname, "qid": q.id, "type": q.type, **m,
                         "top1_score": hits[0][1] if hits else np.nan})
            runs[f"{cname}|{sname}|{q.id}"] = [[chunks[i].chunk_id, s] for i, s in hits]
        print(f"   {sname:15s} done {time.time()-t:.0f}s", flush=True)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results" / "retrieval_per_question.csv", index=False)
json.dump(runs, open(ROOT / "results" / "retrieval_runs.json", "w", encoding="utf-8"))
metrics = [c for c in df.columns if c.split("@")[0] in ("P", "R", "Hit", "nDCG", "Cov", "DocR", "DocP", "BothVersions", "CurrentVersion") or c in ("MRR", "DocMRR")]
summ = df[df.type != "unanswerable"].groupby(["chunking", "system"])[metrics].mean().round(4)
summ.to_csv(ROOT / "results" / "retrieval_summary.csv")
pd.set_option("display.width", 250)
print(summ[["P@1", "P@5", "R@5", "R@10", "MRR", "Cov@5", "DocR@5"]])
