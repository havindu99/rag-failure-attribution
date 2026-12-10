"""Interactive CLI:  python -m rageval.cli "How many moons does Saturn have?" [--retriever hybrid_rerank] [--model qwen1.5b]
Shows the answer, the retrieved passages (with scores / version dates) and whether a conflict or a low-confidence
abstention was triggered."""
import argparse, sys, json
from .corpus import load_documents, build_chunks, ROOT
from .retrievers import BM25Retriever, DenseRetriever, HybridRetriever, CrossEncoderReranker
from .generators import LlamaCppGenerator, ExtractiveGenerator, AnthropicGenerator, TransformersGenerator
from .rag import RAGPipeline, ConflictDetector

HF_MODELS = {"hf-qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "hf-qwen0.5b": "Qwen/Qwen2.5-0.5B-Instruct"}   # PyTorch fallback
MODELS = {"qwen1.5b": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "qwen3b": "qwen2.5-3b-instruct-q4_k_m.gguf"}


def build(retriever="hybrid_rerank", model="qwen1.5b", k=4, gate=None, conflicts=True, chunk=(900, 150)):
    docs = load_documents(); chunks = build_chunks(docs, *chunk)
    bm25 = BM25Retriever(chunks)
    if retriever == "bm25": r = bm25
    else:
        dense = DenseRetriever(chunks, tag="c%d" % chunk[0])
        r = {"dense": dense, "hybrid": HybridRetriever(bm25, dense)}.get(retriever) or CrossEncoderReranker(HybridRetriever(bm25, dense))
    if model == "extractive": gen = ExtractiveGenerator()
    elif model.startswith("hf-"): gen = TransformersGenerator(HF_MODELS[model])
    elif model.startswith("claude"): gen = AnthropicGenerator(model)
    else: gen = LlamaCppGenerator(str(ROOT / "models" / MODELS[model]))
    cd = ConflictDetector(None) if conflicts else None      # version signal only (no NLI model needed)
    return RAGPipeline(chunks, r, gen, k=k, gate_threshold=gate, conflict_detector=cd, newest_first=conflicts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question"); ap.add_argument("--retriever", default="hybrid_rerank", choices=["bm25", "dense", "hybrid", "hybrid_rerank"])
    ap.add_argument("--model", default="qwen1.5b"); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--gate", type=float, default=None, help="abstain if best rerank score < this")
    ap.add_argument("--no-conflicts", action="store_true")
    a = ap.parse_args(argv)
    p = build(a.retriever, a.model, a.k, a.gate, not a.no_conflicts)
    r = p.answer(a.question)
    print("\nQ:", a.question, "\nA:", r.answer)
    if r.gated: print("(abstained by confidence gate)")
    if r.conflict.get("any"): print("[!] possible conflicting versions:", r.conflict.get("versions"))
    print("\nSources:")
    for c, s in zip(r.chunks, r.scores):
        print(f"  {s:7.3f}  {c.title} (version {c.date}) § {c.section or '-'}\n           {c.text[:110]!r}...")


if __name__ == "__main__":
    main()
