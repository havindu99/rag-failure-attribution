"""Retrievers: BM25, dense (bge-small), hybrid (Reciprocal Rank Fusion), and cross-encoder reranking.

All retrievers share one interface:  retrieve(query, k) -> list[(chunk_index, score)]
Dense embeddings are cached on disk keyed by (model, chunk-config) so experiments are cheap.
"""
from __future__ import annotations
import hashlib, pathlib, re
import numpy as np
from rank_bm25 import BM25Okapi

from .corpus import Chunk, ROOT

CACHE = ROOT / "results" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

STOP = set("""a an the of in on at to for from by with and or is are was were be been being as that this these those
it its which who whom what when where why how do does did has have had not no can could would should will""".split())


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+(?:[.\-][0-9]+)?", text.lower())
    return [t for t in toks if t not in STOP]


def _norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        # prepend title: it is the strongest cheap metadata signal
        self.bm25 = BM25Okapi([tokenize(c.title + " " + c.text) for c in chunks], k1=1.2, b=0.75)

    def retrieve(self, query: str, k: int = 10):
        s = self.bm25.get_scores(tokenize(query))
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]

    def scores(self, query):
        return np.asarray(self.bm25.get_scores(tokenize(query)))


class DenseRetriever:
    name = "dense"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, chunks: list[Chunk], model: str = "BAAI/bge-small-en-v1.5", tag: str = ""):
        from fastembed import TextEmbedding
        self.chunks, self.model_name = chunks, model
        self.model = TextEmbedding(model)
        key = hashlib.md5((model + tag + str(len(chunks)) + chunks[0].text[:50] + chunks[-1].text[-50:]).encode()).hexdigest()[:12]
        f = CACHE / f"emb_{key}.npy"
        if f.exists():
            self.emb = np.load(f)
        else:
            texts = [f"{c.title}. {c.text}" for c in chunks]
            self.emb = _norm(np.array(list(self.model.embed(texts, batch_size=32))))
            np.save(f, self.emb)

    def embed_query(self, q: str):
        return _norm(np.array(list(self.model.embed([self.QUERY_PREFIX + q]))))[0]

    def scores(self, query):
        return self.emb @ self.embed_query(query)

    def retrieve(self, query: str, k: int = 10):
        s = self.scores(query)
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]


class HybridRetriever:
    """Reciprocal Rank Fusion of BM25 and dense rankings (Cormack et al. 2009), optional weights."""
    name = "hybrid"

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, rrf_k: int = 60, w_bm25=1.0, w_dense=1.0, depth=50):
        self.bm25, self.dense, self.rrf_k, self.w = bm25, dense, rrf_k, (w_bm25, w_dense)
        self.depth, self.chunks = depth, bm25.chunks

    def retrieve(self, query: str, k: int = 10):
        fused: dict[int, float] = {}
        for w, r in zip(self.w, (self.bm25, self.dense)):
            for rank, (i, _) in enumerate(r.retrieve(query, self.depth)):
                fused[i] = fused.get(i, 0.0) + w / (self.rrf_k + rank + 1)
        top = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [(i, float(s)) for i, s in top]


class CrossEncoderReranker:
    """Two-stage retrieval: first-stage retriever -> cross-encoder rerank of the top `depth` candidates."""

    def __init__(self, first_stage, model: str = "Xenova/ms-marco-MiniLM-L-6-v2", depth: int = 30):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.first, self.depth, self.chunks = first_stage, depth, first_stage.chunks
        self.model = TextCrossEncoder(model_name=model)
        self.name = f"{first_stage.name}+rerank"

    def score_pairs(self, query: str, texts: list[str]) -> np.ndarray:
        return np.array(list(self.model.rerank(query, texts)), dtype=float)

    def retrieve(self, query: str, k: int = 10):
        cands = self.first.retrieve(query, self.depth)
        texts = [f"{self.chunks[i].title}. {self.chunks[i].text}" for i, _ in cands]
        sc = self.score_pairs(query, texts)
        order = np.argsort(-sc)[:k]
        return [(cands[o][0], float(sc[o])) for o in order]


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))
