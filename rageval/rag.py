"""The RAG pipeline: retrieve -> (optional gate) -> (optional conflict analysis) -> generate."""
from __future__ import annotations
import re, time
from dataclasses import dataclass, field
import numpy as np

from .generators import ABSTAIN, is_abstention
from .corpus import Chunk
from .retrievers import tokenize, sigmoid


def base_doc(doc_id: str) -> str:
    """international_space_station_2011 -> international_space_station (strip archive-year suffix)."""
    return re.sub(r"_\d{4}$", "", doc_id)


class ConflictDetector:
    """Detects potentially conflicting evidence among retrieved chunks. Two signals:
      1. version signal : chunks of the same article but different revision dates (temporal conflict)
      2. NLI signal     : the most question-relevant sentence of two chunks from different docs contradicts
    """

    def __init__(self, nli=None, nli_threshold: float = 0.5):
        self.nli, self.thr = nli, nli_threshold

    @staticmethod
    def _best_sentence(question: str, text: str) -> str:
        q = set(tokenize(question))
        sents = [s for s in re.split(r"(?<=[.!?])\s+|\n", text) if len(s.split()) >= 3]
        if not sents:
            return text
        return max(sents, key=lambda s: len(q & set(tokenize(s))) / (1 + 0.02 * len(s.split())))

    def detect(self, question: str, chunks: list[Chunk]) -> dict:
        groups: dict[str, set] = {}
        for c in chunks:
            groups.setdefault(base_doc(c.doc_id), set()).add(c.date)
        version_conflict = [b for b, dates in groups.items() if len(dates) > 1]
        nli_conflict = False
        if self.nli is not None:
            sents = [(c.doc_id, self._best_sentence(question, c.text)) for c in chunks]
            for i in range(len(sents)):
                for j in range(i + 1, len(sents)):
                    if sents[i][0] != sents[j][0]:
                        _, con = self.nli.entail_contra([sents[i][1]], sents[j][1])
                        if con >= self.thr:
                            nli_conflict = True
        return {"version_conflict": bool(version_conflict), "versions": version_conflict, "nli_conflict": nli_conflict,
                "any": bool(version_conflict) or nli_conflict}


@dataclass
class RAGResult:
    question: str
    answer: str
    chunks: list[Chunk]
    scores: list[float]
    gated: bool = False
    conflict: dict = field(default_factory=dict)
    latency_s: float = 0.0


class RAGPipeline:
    def __init__(self, chunks: list[Chunk], retriever, generator, k: int = 4,
                 gate_threshold: float | None = None, conflict_detector: ConflictDetector | None = None,
                 newest_first: bool = False, name: str = ""):
        self.chunks, self.retriever, self.generator, self.k = chunks, retriever, generator, k
        self.gate, self.cd, self.newest_first = gate_threshold, conflict_detector, newest_first
        self.name = name or getattr(retriever, "name", "rag")

    def retrieve(self, question: str, k: int | None = None):
        hits = self.retriever.retrieve(question, k or self.k)
        return [self.chunks[i] for i, _ in hits], [s for _, s in hits]

    def contexts_for_prompt(self, chunks: list[Chunk], conflict: dict | None = None):
        ctx = [{"title": c.title, "date": c.date, "text": c.text} for c in chunks]
        if conflict and conflict.get("any"):
            if self.newest_first:               # only re-order when a conflict was detected
                ctx.sort(key=lambda c: c["date"], reverse=True)
            ctx.insert(0, {"title": "SYSTEM NOTE", "date": "-", "text":
                "Warning: the passages below come from different versions of the same source and may contain "
                "outdated or conflicting facts. Prefer the most recent version date, and mention the older value."})
        return ctx

    def answer(self, question: str, chunks=None, scores=None) -> RAGResult:
        t0 = time.time()
        if chunks is None:
            chunks, scores = self.retrieve(question)
        scores = scores or []
        if self.gate is not None and scores and max(scores) < self.gate:
            return RAGResult(question, ABSTAIN, chunks, scores, gated=True, latency_s=time.time() - t0)
        conflict = self.cd.detect(question, chunks) if self.cd else {}
        ans = self.generator.generate(question, self.contexts_for_prompt(chunks, conflict))
        return RAGResult(question, ans, chunks, scores, conflict=conflict, latency_s=time.time() - t0)
