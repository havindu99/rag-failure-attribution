"""Evaluation: retrieval metrics, generation metrics, error classification and failure attribution."""
from __future__ import annotations
import re
import numpy as np

from . import metrics as M
from .generators import is_abstention, is_pure_abstention
from .qa import Question, gold_sets
from .corpus import Chunk

KS = (1, 3, 5, 10)
_CONFLICT_LANG = re.compile(r"\b(older|previous|earlier|outdated|conflict|disagree|differs?|different version|"
                            r"whereas|while the|however|updated|more recent|newer|newest|latest)\b", re.I)


# =============================================================================== retrieval
def evaluate_retrieval(q: Question, ranked_chunks: list[Chunk], all_chunks: list[Chunk]) -> dict:
    """Metrics for one question given a ranked list (>=10) of retrieved chunks."""
    ids = [c.chunk_id for c in ranked_chunks]
    docs = [c.doc_id for c in ranked_chunks]
    per_ev, rel, rel_docs = gold_sets(q, all_chunks)
    out = {}
    if q.type == "unanswerable":
        return out
    for k in KS:
        out[f"P@{k}"] = M.precision_at_k(ids, rel, k)
        out[f"R@{k}"] = M.recall_at_k(ids, rel, k)
        out[f"Hit@{k}"] = M.hit_at_k(ids, rel, k)
        out[f"nDCG@{k}"] = M.ndcg_at_k(ids, rel, k)
        # evidence coverage: fraction of evidence SPANS that have >=1 gold chunk in the top-k (chunking-independent recall)
        out[f"Cov@{k}"] = float(np.mean([bool(set(ids[:k]) & s) for s in per_ev.values()]))
        d = M.doc_level(docs[:k], rel_docs, k)
        out[f"DocR@{k}"] = d["doc_recall"]
        out[f"DocP@{k}"] = d["doc_precision"]
    out["MRR"] = M.reciprocal_rank(ids, rel)
    out["DocMRR"] = M.doc_level(docs, rel_docs, 10)["doc_mrr"]
    first = next((i + 1 for i, c in enumerate(ids) if c in rel), None)
    out["first_rel_rank"] = first if first else 99
    if q.type == "conflicting":
        # a conflict can only be detected if BOTH versions are retrieved
        for k in KS:
            ev_cov = [bool(set(ids[:k]) & s) for s in per_ev.values()]
            roles = [e.get("role") for e in q.evidence]
            cur = [c for c, r in zip(ev_cov, roles) if r == "current"]
            old = [c for c, r in zip(ev_cov, roles) if r == "archived"]
            out[f"BothVersions@{k}"] = float(all(cur) and all(old)) if cur and old else float("nan")
            out[f"CurrentVersion@{k}"] = float(all(cur)) if cur else float("nan")
    return out


# =============================================================================== generation
def _supported(nli, contexts: list[str], claim: str, thr=0.5):
    ent, con = nli.entail_contra(contexts, claim)
    return ent, con


def _grounded(claim: str, contexts: list[str]) -> bool:
    """Cheap lexical grounding: every number in the claim appears in the context and >=70% of content words do."""
    ctx = " " + M.normalize(" ".join(contexts)) + " "
    nums = re.findall(r"\d[\d.]*\d|\d", M.normalize(claim))
    if any((" " + n + " ") not in ctx and n not in ctx for n in nums):
        return False
    from .retrievers import tokenize
    toks = tokenize(M.normalize(claim))
    if not toks:
        return True
    return sum(t in ctx for t in toks) / len(toks) >= 0.7


def _entities_grounded(claim: str, contexts: list[str]) -> bool:
    """Strict entity grounding: every number and every capitalised/acronym token (except the first word of the claim)
    must literally occur in the retrieved context. Catches what NLI misses: entity substitution
    (e.g. a Halley's-Comet date attached to Hale-Bopp) and invented names/numbers."""
    ctx = " " + M.normalize(" ".join(contexts)) + " "
    # tolerate surface variation that is not a factual change: possessives, currency symbols and parenthesised unit conversions
    claim = re.sub(r"[\u2019']s\b", "", claim)
    claim = re.sub(r"\(\s*[\d.,]+\s*[A-Za-z\u00b2\u00b3/\u00b0%]+(?:\s*[\d.,]+\s*[A-Za-z]+)?\s*\)", " ", claim)
    claim = claim.replace("$", " ")
    words = claim.split()
    from .retrievers import STOP
    starters = STOP | {"answer", "according", "both", "there", "however", "also", "approximately", "about", "since", "during", "after", "before", "one", "two"}
    cand = [w for i, w in enumerate(words) if not (i == 0 and re.sub(r"\W", "", w).lower() in starters)]
    ents = [re.sub(r"[^\w\-.]", "", w).strip(".-") for w in cand if re.match(r"^[\"'(]?[A-Z0-9]", w)]
    nums = re.findall(r"\d[\d,]*(?:\.\d+)?", claim)
    for e in ents + nums:
        e = M.normalize(e)
        if len(e) > 1 and e not in ctx:
            return False
    return True


def _strip_format_labels(answer: str) -> str:
    """Structured prompt variants answer as 'Supported: ... / Not stated: ...'. The labels are not claims: drop the
    'Not stated' lines (gap statements) and the 'Supported:' prefix so that they are not judged as unsupported text."""
    lines = [l for l in answer.splitlines() if not re.match(r"\s*not stated\s*:", l, re.I)]
    return re.sub(r"(?im)^\s*supported\s*:\s*", "", "\n".join(lines)).strip() or answer


def faithfulness(nli, answer: str, contexts: list[str], thr: float = 0.5) -> dict:
    """Claim-level faithfulness. Abstentions / meta statements are not claims.
    A claim is SUPPORTED iff (a) NLI entailment >= thr against some retrieved chunk AND (b) all its numbers and named
    entities literally occur in the retrieved context (strict grounding). We also record the NLI-only and a lenient
    lexical variant so the judge design can be ablated (see report, judge validation)."""
    answer_raw, answer = answer, _strip_format_labels(answer)
    claims = [c for c in M.split_claims(answer) if not is_abstention(c)]
    nan = float("nan")
    if is_pure_abstention(answer) or not claims:
        return {"n_claims": 0, "faithfulness": nan, "faithfulness_nli": nan, "faithfulness_lex": nan,
                "unsupported": [], "contradicted": [], "hallucinated": False}
    sup, nli_ok_n, lex, unsup, contra = 0, 0, 0, [], []
    for c in claims:
        ent, con = _supported(nli, contexts, c)
        n_ok, g_ok = ent >= thr, _entities_grounded(c, contexts)
        nli_ok_n += n_ok; lex += _grounded(c, contexts); sup += (n_ok and g_ok)
        if not (n_ok and g_ok):
            unsup.append(c)
        if con >= 0.5:
            contra.append(c)
    n = len(claims)
    return {"n_claims": n, "faithfulness": sup / n, "faithfulness_nli": nli_ok_n / n, "faithfulness_lex": lex / n,
            "unsupported": unsup, "contradicted": contra, "hallucinated": len(unsup) > 0}


def context_relevance(reranker, question: str, chunks: list[Chunk]) -> float:
    """Mean cross-encoder relevance (sigmoid of ms-marco logit) of the retrieved chunks to the question.
    Judge-based, so it also works for questions with no gold evidence (unanswerable)."""
    if not chunks:
        return float("nan")
    from .retrievers import sigmoid
    sc = reranker.score_pairs(question, [f"{c.title}. {c.text}" for c in chunks])
    return float(np.mean(sigmoid(sc)))


def answer_correctness(q: Question, answer: str, embedder=None) -> dict:
    out = {"abstained": is_abstention(answer), "pure_abstain": is_pure_abstention(answer)}
    out["token_f1"] = M.token_f1(answer, q.gold_answer) if q.type != "unanswerable" else float("nan")
    if embedder is not None and q.type != "unanswerable":
        v = np.array(list(embedder.embed([answer, q.gold_answer])))
        out["sem_sim"] = float(v[0] @ v[1] / (np.linalg.norm(v[0]) * np.linalg.norm(v[1]) + 1e-9))
    if q.type == "answerable":
        km = M.key_match(answer, q.answer_keys)
        out["key_match"] = km
        out["correct"] = bool(km == 1.0 and not out["pure_abstain"])
    elif q.type == "partial":
        km = M.key_match(answer, q.answer_keys)
        out["key_match"] = km
        out["part_correct"] = bool(km == 1.0)
        out["gap_acknowledged"] = bool(out["abstained"] and not out["pure_abstain"]) or (
            out["abstained"] and km == 1.0)
        out["correct"] = bool(out["part_correct"] and out["gap_acknowledged"])
    elif q.type == "unanswerable":
        out["correct"] = bool(out["abstained"])
    elif q.type == "conflicting":
        cur = [v for v in q.values if v["current"]][0]
        old = [v for v in q.values if not v["current"]]
        cur_ok = M.contains_any(answer, cur["keys"])
        old_in = any(M.contains_any(answer, o["keys"]) for o in old)
        out["current_value"] = bool(cur_ok)
        out["stale_value"] = bool(old_in and not cur_ok)
        out["mentions_both"] = bool(cur_ok and old_in)
        out["conflict_flagged"] = bool(out["mentions_both"] or (cur_ok and _CONFLICT_LANG.search(answer)))
        out["correct"] = bool(cur_ok)                      # lenient: gives the up-to-date value
        out["correct_strict"] = bool(cur_ok and out["conflict_flagged"])  # also surfaces the disagreement
    return out


# =============================================================================== error analysis
def retrieval_status(q: Question, m: dict, k: int) -> str:
    """Did the retrieved top-k contain the evidence the question needs?"""
    if q.type == "unanswerable":
        return "n/a"
    if q.type == "conflicting":
        both = m.get(f"BothVersions@{k}", 0.0)
        cur = m.get(f"CurrentVersion@{k}", 0.0)
        return "full" if both == 1.0 else ("partial" if cur == 1.0 else "miss")
    cov = m.get(f"Cov@{k}", 0.0)
    return "full" if cov == 1.0 else ("partial" if cov > 0 else "miss")


def retrieval_failure_mode(q: Question, m: dict, k: int) -> str:
    st = retrieval_status(q, m, k)
    if st == "full" or st == "n/a":
        return "none"
    if q.type == "conflicting" and st == "partial":
        return "one_sided_conflict"            # current version found, stale version missing (or vice-versa)
    if m.get("DocR@10", 0) == 0 and m.get("Hit@10", 0) == 0:
        return "wrong_documents"
    if m.get(f"DocR@{k}", 0) == 0:
        return "ranked_too_low"
    if m.get("Hit@10", 0) == 1:
        return "gold_chunk_ranked_too_low"
    return "right_doc_wrong_chunk"


def generation_error_type(q: Question, ans: str, corr: dict, faith: dict | None) -> str:
    """Label HOW the generator failed (only called for incorrect answers)."""
    if corr.get("correct"):
        return "none"
    if q.type == "unanswerable":
        return "hallucinated_answer"           # answered instead of abstaining
    if corr["pure_abstain"]:
        return "over_abstention"               # refused although evidence was available
    if q.type == "conflicting":
        if corr.get("stale_value"):
            return "stale_value"
        if not corr.get("current_value"):
            return "wrong_value"
    if q.type == "partial":
        if corr.get("part_correct") and not corr.get("gap_acknowledged"):
            return "missing_gap_statement"     # answered the easy half and silently ignored the unanswerable half
        if not corr.get("part_correct"):
            return "wrong_value"
    if faith and faith.get("hallucinated"):
        return "unfaithful_to_context"
    return "wrong_value"


def attribute(q: Question, real_ok: bool, oracle_ok: bool, retr_status: str, empty_abstains: bool | None = None) -> str:
    """Counterfactual failure attribution (the 'advanced challenge').

    real_ok     - answer correct with the retrieved context
    oracle_ok   - answer correct when handed the gold evidence only (perfect retrieval)
    retr_status - full | partial | miss (was the needed evidence in the retrieved top-k?)
    empty_abstains - (unanswerable) whether the model abstains with NO context at all
    """
    if real_ok:
        return "ok"
    if q.type == "unanswerable":
        # failure = it answered. Is it the context's fault (misleading retrieval) or the model's (over-compliance)?
        return "retrieval_induced" if empty_abstains else "generation"
    if retr_status != "full":
        return "retrieval" if oracle_ok else "both"
    return "generation_noise" if oracle_ok else "generation"


def status_from_ids(q: Question, ids: list[str], all_chunks: list[Chunk]) -> tuple[str, dict]:
    """Retrieval status of an arbitrary retrieved id list (e.g. exactly the chunks that were given to the LLM)."""
    from .qa import gold_sets
    per_ev, rel, rel_docs = gold_sets(q, all_chunks)
    if q.type == "unanswerable":
        return "n/a", {}
    got = [bool(set(ids) & s) for s in per_ev.values()]
    roles = [e.get("role", "support") for e in q.evidence]
    info = {"cov": float(np.mean(got)) if got else 0.0, "P": M.precision_at_k(ids, rel, max(len(ids), 1)),
            "R": M.recall_at_k(ids, rel, len(ids)), "hit": float(any(i in rel for i in ids))}
    if q.type == "conflicting":
        cur = [g for g, r in zip(got, roles) if r == "current"]
        old = [g for g, r in zip(got, roles) if r == "archived"]
        info["both_versions"] = float(all(cur) and all(old))
        info["current_version"] = float(all(cur))
        st = "full" if (all(cur) and all(old)) else ("partial" if all(cur) else "miss")
    else:
        st = "full" if info["cov"] == 1.0 else ("partial" if info["cov"] > 0 else "miss")
    return st, info
