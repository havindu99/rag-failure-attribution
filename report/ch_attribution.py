import json, pathlib, collections
import pandas as pd, numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
TYPES = ["answerable", "partial", "unanswerable", "conflicting"]
ATTR = ["ok", "retrieval", "both", "generation_noise", "generation", "retrieval_induced"]
LABEL = {"ok": "correct", "retrieval": "Retrieval", "both": "Both (retrieval + generation)", "generation_noise": "Generation - distracted by context",
         "generation": "Generation - incapable even with gold context", "retrieval_induced": "Retrieval-induced (misleading context)"}

def retrieval_modes(df_main, S):
    """For failures whose needed evidence was not fully in the 4 chunks given to the LLM, classify HOW retrieval failed."""
    from rageval.corpus import load_documents, build_chunks
    from rageval.qa import load_questions, gold_sets
    chunks = build_chunks(load_documents(), 900, 150); qs = {q.id: q for q in load_questions()}
    runs = json.load(open(ROOT / "results" / "retrieval_runs.json", encoding="utf-8")); cnt = collections.Counter(); det = []
    for _, r in df_main[(df_main.retr_status.isin(["partial", "miss"])) & (~df_main.correct.astype(bool))].iterrows():
        q = qs[r.qid]; per_ev, rel, rdocs = gold_sets(q, chunks)
        top10 = [c for c, _ in runs[f"c900|hybrid+rerank|{q.id}"]]; top4 = top10[:4]
        docs4 = {c.split("#")[0] for c in top4}
        if q.type == "conflicting" and r.retr_status == "partial": mode = "one version missing (conflict not visible)"
        elif not (rdocs & docs4): mode = "right document absent from top-4"
        elif set(top10[4:]) & rel: mode = "gold passage ranked 5-10 (just below K)"
        else: mode = "right document, wrong passage (gold not in top-10)"
        cnt[mode] += 1
    return cnt

def attribution(r, S, F):
    J = json.load(open(ROOT / "results" / "summary_qwen1.5b.json", encoding="utf-8")); C = J["configs"]
    df = pd.read_csv(ROOT / "results" / "gen_eval_qwen1.5b.csv"); main = df[df.config == "hybrid_rerank"]
    r.h("9  Failure Attribution: Retrieval or Generation? (Advanced Challenge)", 1)
    r.p("This chapter answers RQ4. For every incorrect answer of the main pipeline we apply the counterfactual protocol of Section 5.3: was the evidence in the retrieved context, and would the generator have answered correctly if it had been handed the gold evidence (oracle) or no context at all (empty)?", "j")
    r.h("9.1  The attribution matrix", 2)
    A = C["hybrid_rerank"]["attribution"]; n_fail = sum(v for k, v in A["all"].items() if k != "ok")
    rows = []
    for t in TYPES:
        a = A[t]; rows.append([t] + [str(a.get(k, 0)) for k in ATTR])
    rows.append(["**all**"] + [str(A["all"].get(k, 0)) for k in ATTR])
    r.table(["Category", "Correct", "Retrieval", "Both", "Gen.: noise", "Gen.: capability", "Retr.-induced"], rows, [3.0, 1.8, 2.2, 1.8, 2.4, 2.8, 2.6],
            "Attribution of the 100 answers of the hybrid + rerank pipeline (counts; 25 questions per category).", font=8.5)
    r.fig(F["f11_attribution_qwen1.5b_hybrid_rerank"], "Share of questions per attribution class and category (hybrid + rerank).", 14)
    rs = lambda k: A["all"].get(k, 0)
    retr_side = rs("retrieval") + rs("both") + rs("retrieval_induced"); gen_side = rs("generation") + rs("generation_noise")
    r.p(f"Of the {n_fail} failures, **{rs('retrieval')} ({rs('retrieval')/n_fail:.0%}) are purely retrieval failures** (the evidence was not in the context, and the generator succeeds when given it), **{rs('generation')} ({rs('generation')/n_fail:.0%}) are purely generation failures** (the evidence was present or even the only thing shown, and the model still failed), {rs('generation_noise')} ({rs('generation_noise')/n_fail:.0%}) are *context-noise* failures (the evidence was present but the model failed only in the presence of other passages), {rs('both')} ({rs('both')/n_fail:.0%}) are compound, and {rs('retrieval_induced')} ({rs('retrieval_induced')/n_fail:.0%}) are retrieval-induced hallucinations on unanswerable questions. Counting the classes that involve a retrieval cause (retrieval, both, retrieval-induced) gives {retr_side} failures, against {gen_side} that are purely generation-side. The answer to the question 'retrieval or generation?' is therefore **'both, in a pattern that depends on the question category'**, not a single number.", "j")
    r.h("9.2  Pattern by category", 2)
    r.bullets([
        f"**Answerable ({sum(v for k,v in A['answerable'].items() if k!='ok')} failures).** Retrieval-dominated: the generator reaches {C['hybrid_rerank']['oracle_correct']['answerable']:.2f} with oracle evidence, and almost every miss is a case where the retrieved passages did not contain the specific infobox row.",
        f"**Partial ({sum(v for k,v in A['partial'].items() if k!='ok')} failures).** Generation-dominated. Most are classed 'both' only because retrieval *also* missed the supported half; the oracle run fails them as well (oracle accuracy {C['hybrid_rerank']['oracle_correct']['partial']:.2f}), i.e. the generator would have failed even with perfect retrieval. This is the largest block of failures in the study and it is not a retrieval problem.",
        f"**Unanswerable ({sum(v for k,v in A['unanswerable'].items() if k!='ok')} failures).** All of them are *retrieval-induced*: with an empty context the model abstains on 25 of 25, so the hallucination is caused by the misleading, on-topic context that retrieval supplies. The generator is the component that fails to say 'not stated', but retrieval is the trigger - a distinction that changes the remedy (gate on retrieval confidence instead of retraining the model).",
        f"**Conflicting ({sum(v for k,v in A['conflicting'].items() if k!='ok')} failures).** Mixed: retrieval misses where one version is not retrieved, and *context-noise / generation* failures where both versions are in the context and the model copies the stale one (oracle accuracy {C['hybrid_rerank']['oracle_correct']['conflicting']:.2f}: with only the gold chunks the model usually picks the current value, but loses it among four mixed passages).",
    ])
    r.h("9.3  How retrieval fails", 2)
    cnt = retrieval_modes(main, S)
    tot = sum(cnt.values())
    rows = [[k, str(v), f"{v/tot:.0%}"] for k, v in cnt.most_common()]
    r.table(["Retrieval failure mode (incorrect answers with incomplete evidence)", "Count", "Share"], rows, [10.5, 2.0, 2.0], f"How the {tot} retrieval-side failures arise (hybrid + rerank, K = 4).")
    r.p("The dominant retrieval failure is not 'the wrong article': document-level recall is above 0.97. It is 'right article, wrong passage', in which a neighbouring infobox row or a sentence about the same entity outranks the one that holds the asked value. Increasing K or reranking over a deeper candidate pool would fix the 'ranked just below K' share (a few points of accuracy, at the cost of a longer context and more distraction); the 'gold not in top-10' share needs better query-passage matching, for example query decomposition or a reranker fine-tuned on infobox-style text.", "j")
    r.h("9.4  How generation fails", 2)
    ge = C["hybrid_rerank"]["gen_errors"]; tot = sum(ge.values())
    names = {"missing_gap_statement": "answers the supported half, silently or falsely completes the other half", "hallucinated_answer": "answers an unanswerable question",
             "stale_value": "reports the outdated version of a conflicting fact", "wrong_value": "faithful to context but wrong value (wrong row / entity)", "unfaithful_to_context": "claim unsupported by the retrieved context", "over_abstention": "refuses although evidence is present"}
    rows = [[k, names.get(k, k), str(v), f"{v/tot:.0%}"] for k, v in sorted(ge.items(), key=lambda x: -x[1])]
    r.table(["Mode", "Description", "Count", "Share"], rows, [3.6, 8.0, 1.6, 1.6], "Generator error taxonomy over all incorrect answers (hybrid + rerank). Note: modes are not exclusive to generation-attributed failures.", font=8.5)
    r.fig(F["f13_errors_qwen1.5b"], "Generator error types for the advanced pipeline.", 11)
    r.p("The three leading modes share one root: the generator treats the prompt as a request to produce *an* answer, not to *verify support*. It completes sentences (missing gap statements), answers on-topic-but-insufficient context (hallucinated answers) and copies whichever value comes first (stale values). Plain 'wrong value' errors, where the model reads the wrong row, are a minority, so reading comprehension in the narrow sense is not the main limitation.", "j")
    r.h("9.5  Oracle versus real context", 2)
    r.fig(F["f12_oracle_qwen1.5b"], "Accuracy with the retrieved context versus the oracle (gold) context.", 12.5)
    r.p("The gap between the bars is the cost of imperfect retrieval and is concentrated in answerable and conflicting questions. For partial questions both bars are low (the generator limits performance) and for unanswerable questions the oracle bar is 'empty context', where the model is perfect - the cleanest demonstration that the retrieved text, not the model's memory, causes the errors. Where retrieval is the bottleneck the remedy is better retrieval; where the oracle bar is also low the remedy is a better generator, prompt or verification step, and no amount of retrieval tuning will help.", "j")
    r.h("9.6  Attribution across pipeline configurations", 2)
    rows = []
    for c, nm in [("naive", "naive"), ("hybrid_rerank", "hybrid + rerank"), ("advanced", "advanced")]:
        a = C[c]["attribution"]["all"]; rows.append([nm] + [str(a.get(k, 0)) for k in ATTR])
    r.table(["Configuration", "Correct", "Retrieval", "Both", "Gen.: noise", "Gen.: capability", "Retr.-induced"], rows, [3.4, 1.8, 2.2, 1.8, 2.4, 2.8, 2.6], "Attribution counts per configuration (100 questions each).", font=8.5)
    a0, a1 = C["naive"]["attribution"]["all"], C["hybrid_rerank"]["attribution"]["all"]
    r.p(f"Moving from the naive to the reranked pipeline halves the pure retrieval failures ({a0.get('retrieval',0)} → {a1.get('retrieval',0)}) - the retrieval improvements measured in Chapter 7 are real - but increases retrieval-induced hallucinations ({a0.get('retrieval_induced',0)} → {a1.get('retrieval_induced',0)}) and context-noise failures ({a0.get('generation_noise',0)} → {a1.get('generation_noise',0)}), because better-matched context both tempts the model on unanswerable questions and contains more near-miss rows. The net effect on accuracy is therefore close to zero. This is a general lesson: improving retrieval changes *which* failures occur, and a system whose generator cannot say 'not stated' converts each retrieval improvement into new hallucinations unless a safeguard (here the gate) is added.", "j")
    r.h("9.7  Decision procedure for practitioners", 2)
    r.code("""if answer wrong:
    if evidence not in retrieved context:
        run generator with gold context
        -> correct : fix RETRIEVAL   (chunking, hybrid, reranker, K, query rewriting)
        -> wrong   : fix BOTH, start with the generator (it fails even with perfect context)
    else (evidence was retrieved):
        run generator with gold context only
        -> correct : generator is DISTRACTED -> fewer/cleaner chunks, ordering, verification
        -> wrong   : GENERATOR cannot do the task -> bigger model, prompt, constrained output
    if question unanswerable and model answered:
        run generator with empty context
        -> abstains: retrieval-INDUCED -> confidence gate, abstention training
        -> answers : parametric over-compliance -> prompt / model""")
