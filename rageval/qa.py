"""Question set loading and gold-label resolution (span-based -> chunk ids)."""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from .corpus import ROOT, Chunk

TYPES = ["answerable", "partial", "unanswerable", "conflicting"]


@dataclass
class Question:
    id: str
    type: str
    question: str
    gold_answer: str
    answer_keys: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    values: list = field(default_factory=list)
    missing_info: str = ""
    scope: str = ""
    near_docs: list = field(default_factory=list)

    @property
    def answerable_in_corpus(self) -> bool:
        return self.type != "unanswerable"


def load_questions(path=None) -> list[Question]:
    path = path or ROOT / "data" / "qa.jsonl"
    out = []
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        out.append(Question(**{k: d[k] for k in Question.__dataclass_fields__ if k in d}))
    return out


def relevant_chunks(q: Question, chunks: list[Chunk], min_frac: float = 0.5) -> dict[int, set[str]]:
    """Return {evidence_index: {chunk_id,...}} - the chunks that contain >= min_frac of each evidence span.
    Always includes the best-overlapping chunk so every span has at least one gold chunk."""
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    out = {}
    for i, ev in enumerate(q.evidence):
        s, e = ev["start"], ev["end"]
        best, best_ov, ids = None, -1, set()
        for c in by_doc.get(ev["doc_id"], []):
            ov = max(0, min(e, c.end) - max(s, c.start))
            if ov > best_ov:
                best, best_ov = c, ov
            if ov >= min_frac * (e - s):
                ids.add(c.chunk_id)
        if not ids and best is not None:
            ids.add(best.chunk_id)
        out[i] = ids
    return out


def gold_sets(q: Question, chunks: list[Chunk]):
    per_ev = relevant_chunks(q, chunks)
    all_ids = set().union(*per_ev.values()) if per_ev else set()
    docs = {ev["doc_id"] for ev in q.evidence}
    return per_ev, all_ids, docs


def oracle_chunk_ids(q: Question, chunks: list[Chunk]) -> list[str]:
    """The single best (max span overlap) chunk for every evidence span - i.e. perfect retrieval."""
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    ids = []
    for ev in q.evidence:
        s, e = ev["start"], ev["end"]
        best = max(by_doc.get(ev["doc_id"], []), key=lambda c: (max(0, min(e, c.end) - max(s, c.start)), -abs(c.start - s)))
        if best.chunk_id not in ids:
            ids.append(best.chunk_id)
    return ids
