import pandas as pd, numpy as np, pathlib
from scipy import stats
ROOT = pathlib.Path(__file__).resolve().parents[1]
SYS = ["bm25", "dense", "hybrid", "bm25+rerank", "dense+rerank", "hybrid+rerank"]

def retrieval(r, S, F):
    pq = pd.read_csv(ROOT / "results" / "retrieval_per_question.csv"); pa = pq[pq.type != "unanswerable"]
    m = pa[pa.chunking == "c900"].groupby("system").mean(numeric_only=True).reindex(SYS)
    c4 = pa[pa.chunking == "c400"].groupby("system").mean(numeric_only=True)
    r.h("7  Results: Retrieval", 1)
    r.p(f"This chapter answers RQ1. Retrieval metrics are computed on the {len(pa[(pa.chunking=='c900')&(pa.system=='bm25')])} questions that have gold evidence (answerable, partial, conflicting); the main chunk size is 900 characters ({S['n_chunks900']:,} chunks).", "j")
    r.h("7.1  Overall retrieval quality", 2)
    rows = [[s, f"{m.loc[s,'P@1']:.3f}", f"{m.loc[s,'P@5']:.3f}", f"{m.loc[s,'R@1']:.3f}", f"{m.loc[s,'R@5']:.3f}", f"{m.loc[s,'R@10']:.3f}",
             f"{m.loc[s,'MRR']:.3f}", f"{m.loc[s,'nDCG@5']:.3f}", f"{m.loc[s,'Cov@5']:.3f}", f"{m.loc[s,'DocR@5']:.3f}", f"{m.loc[s,'DocMRR']:.3f}"] for s in SYS]
    r.table(["System", "P@1", "P@5", "R@1", "R@5", "R@10", "MRR", "nDCG@5", "Cov@5", "DocR@5", "DocMRR"], rows,
            [3.0, 1.2, 1.2, 1.2, 1.2, 1.3, 1.3, 1.5, 1.4, 1.5, 1.5], "Retrieval metrics at chunk size 900 (75 questions with gold evidence). P = precision, R = chunk-level recall, Cov = evidence coverage, Doc* = document-level.", font=8)
    b = m["MRR"].idxmax()
    r.p(f"**Reranking is the single most effective component.** Adding the cross-encoder raised MRR from {m.loc['bm25','MRR']:.3f} to {m.loc['bm25+rerank','MRR']:.3f} for BM25, from {m.loc['dense','MRR']:.3f} to {m.loc['dense+rerank','MRR']:.3f} for dense retrieval and from {m.loc['hybrid','MRR']:.3f} to {m.loc['hybrid+rerank','MRR']:.3f} for hybrid retrieval. The gain shrinks as the first stage improves, which is expected: the reranker mostly repairs *ordering* inside the candidate pool, and a better first stage leaves less to repair. The best MRR ({m.loc[b,'MRR']:.3f}) belongs to {b}; the best systems are statistically close to each other (Section 7.5).", "j")
    r.p(f"**Fusion helps the first stage.** Hybrid retrieval (MRR {m.loc['hybrid','MRR']:.3f}) beats both BM25 ({m.loc['bm25','MRR']:.3f}) and dense retrieval ({m.loc['dense','MRR']:.3f}) on rank-sensitive metrics, because lexical and semantic rankers fail on different questions. On evidence coverage@5, however, dense retrieval ({m.loc['dense','Cov@5']:.3f}) is on par with or slightly above hybrid ({m.loc['hybrid','Cov@5']:.3f}): fusion improves the ordering of what is found more than the set that is found.", "j")
    r.p(f"**Precision@K is low by construction.** Most questions have one or two gold chunks, so Precision@5 is bounded by 0.2–0.4; even the best system obtains only {m['P@5'].max():.3f}. This is not a failure of retrieval but a property of the metric; the more informative statement is that the best systems place a gold chunk first for {m['P@1'].max():.0%} of questions (P@1) and within the top 5 for about {m['Cov@5'].max():.0%} of evidence spans.", "j")
    r.fig(F["f03_pr_at_k"], "Precision@K, chunk-level Recall@K and evidence coverage@K versus K (chunk size 900).", 16.3)
    r.h("7.2  Relevant-document retrieval versus passage retrieval", 2)
    r.p(f"Document-level recall@5 is {m['DocR@5'].min():.2f}–{m['DocR@5'].max():.2f} for every system, and document-level MRR is {m['DocMRR'].min():.2f}–{m['DocMRR'].max():.2f}: the retrievers almost always find the right *article*. The difficulty therefore lies one level lower, in locating the right *passage inside a long article*. The articles are about 30,000 characters long and contain many near-duplicate facts (several masses, radii, dates), and the answer often sits in a single infobox row that is textually similar to many other rows. Document-level evaluation alone would have wrongly suggested that retrieval was solved - a point developed in Chapter 9, where most retrieval-attributed failures turn out to be 'right document, wrong chunk'.", "j")
    r.fig(F["f04_ranking"], "Ranking quality (MRR, nDCG@5, document recall@5) of the six retrieval systems.", 13.5)
    r.h("7.3  Retrieval by question category", 2)
    t = pa[pa.chunking == "c900"].groupby(["system", "type"])[["MRR", "Cov@5"]].mean().unstack().reindex(SYS)
    rows = [[s] + [f"{t.loc[s,('MRR',ty)]:.2f}" for ty in ["answerable", "partial", "conflicting"]] + [f"{t.loc[s,('Cov@5',ty)]:.2f}" for ty in ["answerable", "partial", "conflicting"]] for s in SYS]
    r.table(["System", "MRR ans.", "MRR part.", "MRR conf.", "Cov@5 ans.", "Cov@5 part.", "Cov@5 conf."], rows, [3.2, 2.1, 2.1, 2.1, 2.2, 2.2, 2.2], "Retrieval by question category (chunk size 900).", font=8.5)
    r.p("**Partially answerable questions are the hardest to retrieve for.** Such a question mentions two topics (for example Apollo 11 *and* astronaut salaries); the retriever is drawn toward the unanswerable half, whose terms are rare or absent, and the passage that holds the answerable half competes with passages that merely share the topic. **Conflicting questions are comparatively easy** to retrieve *a* relevant passage, because the newest article and its archived twin both match the question strongly, but the two versions then compete for the same few slots (next paragraph).", "j")
    r.fig(F["f06_retrieval_by_type"], "Evidence coverage@5 by question category.", 13)
    cf = pa[(pa.chunking == "c900") & (pa.type == "conflicting")].groupby("system")[["CurrentVersion@5", "BothVersions@5", "BothVersions@10"]].mean().reindex(SYS)
    r.p(f"For conflicting questions, a conflict can be *noticed* only if both versions are retrieved. With K = 5 the share of questions where both versions are present ranges from {cf['BothVersions@5'].min():.2f} (best lexical-only {cf['BothVersions@5'].idxmin()}) to {cf['BothVersions@5'].max():.2f} ({cf['BothVersions@5'].idxmax()}); the newest version alone is present for up to {cf['CurrentVersion@5'].max():.2f} of the questions. In the remaining cases the system sees a single version and *cannot* detect the disagreement, however good the generator.", "j")
    r.fig(F["f07_conflict_retrieval"], "For conflicting questions: share of questions where the newest version, or both versions, are in the top 5.", 12.5)
    r.h("7.4  Effect of chunk size", 2)
    rows = []
    for s in ["bm25", "dense", "hybrid", "hybrid+rerank"]:
        if s in c4.index:
            rows.append([s, f"{c4.loc[s,'MRR']:.3f}", f"{m.loc[s,'MRR']:.3f}", f"{c4.loc[s,'Cov@5']:.3f}", f"{m.loc[s,'Cov@5']:.3f}", f"{c4.loc[s,'R@5']:.3f}", f"{m.loc[s,'R@5']:.3f}"])
    r.table(["System", "MRR @400", "MRR @900", "Cov@5 @400", "Cov@5 @900", "R@5 @400", "R@5 @900"], rows, [3.0, 2.2, 2.2, 2.4, 2.4, 2.2, 2.2], "Chunk-size ablation (400 vs 900 characters, 400 uses 3,744 chunks).", font=8.5)
    r.p(f"Smaller chunks give sharper embeddings but split related infobox rows and sentences across chunks. For first-stage dense and hybrid retrieval the larger chunk is better (dense evidence coverage@5 {c4.loc['dense','Cov@5']:.3f} → {m.loc['dense','Cov@5']:.3f}); with the cross-encoder the two sizes are nearly equivalent (hybrid+rerank MRR {c4.loc['hybrid+rerank','MRR']:.3f} vs {m.loc['hybrid+rerank','MRR']:.3f}; coverage@5 {c4.loc['hybrid+rerank','Cov@5']:.3f} vs {m.loc['hybrid+rerank','Cov@5']:.3f}), because the reranker reads the passage in full and compensates for coarse first-stage granularity. Larger chunks also give the generator more context per slot, which is why 900 is used for the generation experiments. Because gold labels are character spans, these comparisons are not biased by label re-assignment. Chunk-level Recall@K is not strictly comparable across chunk sizes (more chunks per fact at 400); evidence coverage is.", "j")
    r.fig(F["f05_chunking"], "MRR and evidence coverage@5 at chunk sizes 400 and 900.", 13)
    r.h("7.5  Statistical comparison of retrieval systems", 2)
    def rr(sys_, ch="c900"): return pa[(pa.chunking == ch) & (pa.system == sys_)].set_index("qid")
    rows = []
    for a, bname in [("hybrid+rerank", "dense"), ("hybrid+rerank", "hybrid"), ("hybrid+rerank", "bm25"), ("dense+rerank", "hybrid+rerank"), ("hybrid", "dense")]:
        A, B = rr(a), rr(bname); d = (A["MRR"] - B["MRR"]).dropna(); w = int((d > 0).sum()); l = int((d < 0).sum())
        p = stats.binomtest(w, w + l, .5).pvalue if w + l else 1.0
        rows.append([f"{a} vs {bname}", f"{d.mean():+.3f}", f"{w} / {l}", f"{p:.3f}"])
    r.table(["Comparison", "Mean ΔRR", "Wins / losses", "Sign test p"], rows, [6.0, 3.0, 3.2, 3.0], "Paired comparison of reciprocal rank per question (chunk size 900).")
    r.p("Reranking beats the corresponding first stage significantly when the first stage is weak (BM25, dense), but the differences among the three reranked systems and among hybrid versus reranked-hybrid are not significant at 75 questions. We therefore treat hybrid+rerank as the principled default (it is competitive on every category and gives the best conflict coverage and early precision) without claiming it dominates dense+rerank.", "j")
    r.h("7.6  Summary of RQ1", 2)
    r.bullets([
        "Cross-encoder reranking is the largest single improvement; hybrid fusion improves rank quality over either single retriever.",
        "Document-level retrieval is almost perfect (≥ 0.93 recall@5); passage-level retrieval is not - the bottleneck is finding the right passage in a long article.",
        "Partial questions are hardest; conflicting questions retrieve relevant passages but frequently show only one of the two versions.",
        "Chunk size matters for first-stage retrievers but not for reranked pipelines at these settings.",
    ])
