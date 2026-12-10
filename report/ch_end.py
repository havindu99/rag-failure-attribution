import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]

def conclusion(r, S, F):
    J = json.load(open(ROOT / "results" / "summary_qwen1.5b.json", encoding="utf-8")); C = J["configs"]; G = J["gate"]; h = C["hybrid_rerank"]
    A = h["attribution"]["all"]
    r.h("11  Conclusion", 1)
    r.p("We built a complete, reproducible RAG evaluation framework over 40 public documents and 100 machine-validated questions in four categories, and used it to measure retrieval, generation and the origin of failures.", "j")
    r.h("11.1  Answers to the research questions", 2)
    r.bullets([
        "**RQ1 - retrieval.** Hybrid fusion plus cross-encoder reranking gives the best ranking quality; document-level recall is near-perfect, but passage-level precision is limited because infobox rows and near-duplicate sentences compete (Chapter 7).",
        f"**RQ2 - generation.** With a 1.5B generator the main pipeline answers {h['overall']['correct']:.0%} of questions correctly, with strict faithfulness {h['overall']['faithfulness']:.2f} and hallucination rate {h['overall']['hallucination']:.2f}. Differences between pipeline configurations are not statistically significant.",
        f"**RQ3 - question types.** Answerable questions are solved ({h['by_type']['answerable']['correct']:.0%}); partial questions fail because the model completes the missing half ({h['by_type']['partial']['gap_acknowledged']:.0%} gap acknowledgement); unanswerable questions fail because related context invites an answer; conflicting questions are resolved to the current value in {h['by_type']['conflicting']['current_value']:.0%} of cases (baseline) and {C['advanced']['by_type']['conflicting']['current_value']:.0%} with version-aware handling, but the conflict is never reported.",
        f"**RQ4 - retrieval or generation?** Of {sum(v for k,v in A.items() if k!='ok')} failures, {A.get('retrieval',0)} are pure retrieval, {A.get('generation',0)+A.get('generation_noise',0)} generation-side, {A.get('both',0)} compound and {A.get('retrieval_induced',0)} retrieval-induced hallucinations. The split depends on the category, and the largest block (partial questions) is generation-bound.",
        "**Prompt intervention.** A two-example structured prompt raised partial-question accuracy on the 40-question subset from 0.30 to 0.90 and unanswerable accuracy from 0.60 to 0.90 (Section 8.9), at the cost of more refusals on answerable and conflicting questions.",
        f"**RQ5 - engineering features.** The confidence gate is the most valuable single feature (held-out accuracy {G['test_overall_before']:.2f} → {G['test_overall_after']:.2f}); reranking improves retrieval but its benefit is absorbed by generator limits.",
    ])
    r.h("11.2  Main lessons", 2)
    r.bullets([
        "Evaluate retrieval and generation separately and together; end-to-end accuracy alone hid every effect that mattered.",
        "Improving retrieval changes which failures occur: it reduces misses but increases retrieval-induced hallucination unless the system can abstain.",
        "NLI-only faithfulness misses a large part of hallucinations; requiring entity and number grounding detects considerably more.",
        "Validate the metrics themselves: a manual audit found three metric bugs that no automatic check revealed.",
    ])
    r.h("11.3  Future work", 2)
    r.bullets(["Repeat the generation experiments with a stronger LLM through the provided Anthropic/OpenAI-compatible generator and an LLM judge.",
               "Fine-tune the reranker on infobox-style passages and add query decomposition for multi-part questions.",
               "Train or prompt the generator explicitly for verification and abstention; test self-consistency checks.",
               "Scale the question set and add multi-hop questions."])

ABSTRACT = ("This report describes the design, implementation and evaluation of a Retrieval-Augmented Generation (RAG) system over 40 public Wikipedia documents on space exploration, "
 "including archived revisions that provide naturally conflicting facts. A hybrid pipeline (BM25 + dense embeddings with reciprocal rank fusion, cross-encoder reranking, a retrieval-confidence gate and a version-aware conflict detector) "
 "feeds a small local LLM. We evaluate it on 100 machine-validated questions in four categories (answer exists, partially exists, does not exist, conflicting documents) using Precision@K, Recall@K, MRR, "
 "evidence coverage, faithfulness, context relevance, answer correctness and hallucination rate, with confidence intervals and significance tests. A counterfactual protocol (real vs. oracle vs. empty context) attributes every failure to retrieval or generation. "
 "Results show that retrieval is strong at document level but limited at passage level, that the generator is the main bottleneck for partially answerable questions, that unanswerable questions are failed because of misleading retrieved context, "
 "and that a confidence gate is the most effective safeguard. A manual audit shows the importance of validating the automatic judges themselves.")
