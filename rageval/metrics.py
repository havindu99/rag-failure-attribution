"""Metric implementations (pure functions where possible, unit-tested in tests/)."""
from __future__ import annotations
import math, re, string
from collections import Counter

# ----------------------------------------------------------------------------- retrieval

def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the top-k retrieved items that are relevant. Denominator is k (standard definition)."""
    if k <= 0:
        return 0.0
    return sum(1 for r in retrieved[:k] if r in relevant) / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of all relevant items that appear in the top-k."""
    if not relevant:
        return float("nan")
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return float(any(r in relevant for r in retrieved[:k])) if relevant else float("nan")


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(retrieved, 1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(retrieved[:k]) if r in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def doc_level(retrieved_docs: list[str], relevant_docs: set[str], k: int) -> dict:
    """Relevant *document* retrieval: dedupe the doc ids in rank order, then score at document level."""
    seen, ranked = set(), []
    for d in retrieved_docs:
        if d not in seen:
            seen.add(d); ranked.append(d)
    return {"doc_precision": precision_at_k(ranked, relevant_docs, min(k, max(len(ranked), 1))),
            "doc_recall": recall_at_k(ranked, relevant_docs, k),
            "doc_hit": hit_at_k(ranked, relevant_docs, k),
            "doc_mrr": reciprocal_rank(ranked, relevant_docs)}

# ----------------------------------------------------------------------------- text normalisation

def normalize(s: str) -> str:
    s = s.lower().replace("–", "-").replace("−", "-").replace(",", "")
    s = re.sub(r"\[\d+\]", " ", s)
    s = "".join(ch if ch not in set(string.punctuation) - set(".-%/") else " " for ch in s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)  # drop sentence dots but keep decimals
    return re.sub(r"\s+", " ", s).strip()


def contains_any(answer: str, aliases: list[str]) -> bool:
    a = " " + normalize(answer) + " "
    return any((" " + normalize(x) + " ") in a for x in aliases)


def key_match(answer: str, key_groups: list[list[str]]) -> float:
    """Fraction of required key groups present (each group = list of acceptable aliases)."""
    if not key_groups:
        return float("nan")
    return sum(contains_any(answer, g) for g in key_groups) / len(key_groups)


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


def split_claims(answer: str) -> list[str]:
    """Split an answer into atomic-ish claims (sentences), dropping citations and refusals."""
    a = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", answer)
    parts = re.split(r"(?<=[.!?])\s+|\n+", a)
    claims = [p.strip(" -*•") for p in parts if len(p.strip().split()) >= 3]
    return claims
