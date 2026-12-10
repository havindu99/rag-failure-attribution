"""Experiment 2 - generate answers.   python scripts/04_generate.py --model qwen1.5b --config hybrid_rerank --mode real
modes: real   = retrieved context (the actual system)
       oracle = ONLY the gold evidence chunks (perfect retrieval)  -> upper bound for the generator
       empty  = no context at all (used for unanswerable questions to test parametric over-compliance)
Resumable: finished question ids are skipped; LLM outputs are also cached on disk by prompt hash."""
import sys, json, time, argparse, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from rageval.corpus import load_documents, build_chunks
from rageval.qa import load_questions, oracle_chunk_ids
from rageval.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, CrossEncoderReranker
from rageval.generators import LlamaCppGenerator, ExtractiveGenerator, set_prompt
from rageval.rag import RAGPipeline, ConflictDetector

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen1.5b")
ap.add_argument("--config", default="hybrid_rerank", choices=["naive", "bm25", "hybrid_rerank", "advanced"])
ap.add_argument("--mode", default="real", choices=["real", "oracle", "empty"])
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--chunk", default="900,150")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--types", default="")
ap.add_argument("--prompt", default="base", help="prompt variant: base | strict | fewshot")
ap.add_argument("--subset", type=int, default=0, help="keep only questions numbered <= N within each category")
a = ap.parse_args()

set_prompt(a.prompt)
size, ov = map(int, a.chunk.split(","))
docs, qs = load_documents(), load_questions()
if a.types: qs = [q for q in qs if q.type in a.types.split(",")]
if a.subset: qs = [q for q in qs if int(q.id.split("-")[1]) <= a.subset]
if a.limit: qs = qs[:a.limit]
chunks = build_chunks(docs, size, ov)
bymap = {c.chunk_id: c for c in chunks}
out_dir = ROOT / "results" / "gen"; out_dir.mkdir(exist_ok=True, parents=True)
tag = a.config + ("" if a.prompt == "base" else "+" + a.prompt)
out_f = out_dir / f"{a.model}__{tag}__{a.mode}__k{a.k}.jsonl"
done = {json.loads(l)["qid"] for l in open(out_f, encoding="utf-8")} if out_f.exists() else set()

models = {"qwen1.5b": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "qwen3b": "qwen2.5-3b-instruct-q4_k_m.gguf"}
if a.model == "extractive":
    gen = ExtractiveGenerator()
else:
    gen = LlamaCppGenerator(str(ROOT / "models" / models[a.model]))

bm25 = BM25Retriever(chunks)
if a.config == "bm25":
    retr = bm25
else:
    dense = DenseRetriever(chunks, tag="c%d" % size)
    retr = dense if a.config == "naive" else CrossEncoderReranker(HybridRetriever(bm25, dense), depth=30)
cd = None
if a.config == "advanced":
    from rageval.judges import NLIJudge
    cd = ConflictDetector(NLIJudge())
pipe = RAGPipeline(chunks, retr, gen, k=a.k, conflict_detector=cd, newest_first=(a.config == "advanced"), name=a.config)

t0 = time.time()
for n, q in enumerate(qs, 1):
    if q.id in done: continue
    if a.mode == "real":
        r = pipe.answer(q.question)
        rec = {"chunk_ids": [c.chunk_id for c in r.chunks], "scores": r.scores, "conflict": r.conflict}
    elif a.mode == "oracle":
        ids = oracle_chunk_ids(q, chunks)
        ch = [bymap[i] for i in ids]
        r = pipe.answer(q.question, chunks=ch, scores=[1.0] * len(ch))
        rec = {"chunk_ids": ids, "scores": [], "conflict": r.conflict}
    else:
        r = pipe.answer(q.question, chunks=[], scores=[])
        rec = {"chunk_ids": [], "scores": [], "conflict": {}}
    rec.update({"qid": q.id, "type": q.type, "answer": r.answer, "gated": r.gated, "latency_s": round(r.latency_s, 2)})
    with open(out_f, "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
    print(f"[{n}/{len(qs)}] {q.id} {r.latency_s:5.1f}s  {r.answer[:90]!r}", flush=True)
print("done", out_f, f"{time.time()-t0:.0f}s")
