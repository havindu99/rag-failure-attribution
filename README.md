# RAG Failure Attribution

**A small RAG system over public documents, evaluated end to end, with a counterfactual protocol that decides whether each failure comes from retrieval or from generation.**

![architecture](results/figures/f01_architecture.png)

## What this project does

- **Corpus:** 40 Wikipedia articles on space exploration (33 current revisions plus 7 archived revisions, which provide naturally conflicting facts).
- **Pipeline:** sentence-aware chunking, BM25 + dense embeddings (`bge-small-en-v1.5`) fused with reciprocal rank fusion, cross-encoder reranking, a retrieval-confidence gate, a version-aware conflict detector, and a local LLM (Qwen2.5 1.5B / 3B, GGUF).
- **100 machine-validated questions** in four categories (25 each): *answer exists*, *answer partially exists*, *answer does not exist*, *documents conflict*.
- **Metrics**
  - Retrieval: Precision@K, Recall@K, Hit@K, nDCG, MRR, evidence coverage, document-level recall / precision / MRR.
  - Generation: faithfulness (NLI + strict entity grounding), context relevance, answer correctness, hallucination rate.
- **Advanced challenge:** every failure is attributed by re-running the generator with the gold evidence (oracle) and with no context (empty) to one of: retrieval, generation, context noise, compound, retrieval-induced.
- **Extras:** confidence gate, verification layer, model-size ablation (1.5B vs 3B), prompt-variant and K-sweep ablations, judge validation with a manual audit, confidence intervals and significance tests, a 50-page report.

## Main results

Qwen2.5-1.5B, K = 4 passages, all 100 questions.

**Retrieval** (900-character chunks, question-level gold spans)

| System | P@1 | R@5 | MRR | DocR@5 |
|---|---|---|---|---|
| BM25 | 0.253 | 0.542 | 0.407 | 0.933 |
| Dense | 0.267 | 0.671 | 0.465 | 0.993 |
| Hybrid (RRF) | 0.347 | 0.680 | 0.513 | 1.000 |
| Hybrid + rerank | 0.387 | 0.678 | 0.546 | 0.973 |

Finding: the right *document* is almost always found; the right *passage* is the hard part.

**Generation** (hybrid + rerank)

| Category | Correct | Notes |
|---|---|---|
| Answerable | 0.88 | oracle context: 0.96 |
| Partial | 0.16 | model completes the missing half instead of stating the gap |
| Unanswerable | 0.60 | 1.00 with empty context: related passages tempt the model to answer |
| Conflicting | 0.44 | stale value chosen as often as the current one |
| **Overall** | **0.52** | oracle: 0.79; faithfulness 0.72; hallucination 0.36 |

**Failure attribution** (48 failures): 6 pure retrieval, 9 pure generation, 13 context noise, 10 compound, 10 retrieval-induced hallucinations. The answer to "retrieval or generation?" depends on the question category; the largest block (partial questions) is generation-bound.

**What helped**
- Retrieval-confidence gate: unanswerable accuracy 0.54 to 0.92 on the held-out half (AUROC 0.96).
- Few-shot structured prompt (40-question subset): partial 0.30 to 0.90, unanswerable 0.60 to 0.90, at the cost of more refusals elsewhere.
- Larger model (3B, subset): fewer hallucinations, more over-abstention.

Full tables, confidence intervals and discussion are in `report/RAG_Evaluation_Report.pdf`.

## Quick start

```bash
pip install -r requirements.txt
python scripts/00_download_models.py --all      # GGUF models (not stored in the repo)
python run_all.py --list                        # steps
python run_all.py --steps tests                 # sanity check
python run_all.py --steps analysis,figures,report   # rebuild everything from stored generations
python -m rageval.cli "How many moons does Saturn have?"
streamlit run app/demo_app.py                   # interactive demo
```

Windows instructions are in [README_WINDOWS.md](README_WINDOWS.md). Generation on CPU takes about 15 to 30 seconds per question; the stored results in `results/` allow all analyses to be re-run without a model.

Full pipeline, step by step:

```bash
python scripts/01_fetch_corpus.py            # download documents (resumable)
python scripts/01b_sanitize_archived.py      # remove template-leaked future dates from archived revisions
python scripts/02_build_qa.py                # validate the questions (evidence exists, absent terms are absent)
python scripts/03_retrieval_experiments.py   # retrieval metrics
python scripts/04_generate.py --config hybrid_rerank --mode real   # also naive, advanced; modes oracle, empty
python scripts/05_evaluate_generation.py --configs naive,hybrid_rerank,advanced
python scripts/07_analysis.py && python scripts/08_judge_validation.py && python scripts/09_verification.py
python scripts/06_make_figures.py && python report/build_report.py
```

## Repository layout

| Path | Purpose |
|---|---|
| `rageval/` | library: corpus, retrievers, RAG pipeline, generators, judges, metrics, evaluation, CLI |
| `scripts/` | numbered experiment scripts (fetch, QA validation, retrieval, generation, scoring, analysis, ablations) |
| `data/` | raw documents, question authoring files, validated `qa.jsonl` |
| `results/` | metrics, generations, figures, ablation outputs |
| `report/` | report builder and the final report (`.docx`, `.pdf`) |
| `app/` | Streamlit demo |
| `tests/` | unit tests for the metrics, chunker and attribution logic |

## Using a stronger LLM

Swap `LlamaCppGenerator` for `AnthropicGenerator` or `OpenAICompatGenerator` in `rageval/generators.py` (set `ANTHROPIC_API_KEY` or an OpenAI-compatible endpoint). Generations are cached by prompt hash.

## Limitations

- A 1.5B local generator is much weaker than production models, so absolute numbers are low; the analysis method is what transfers.
- 100 questions, one author, one domain; conflicts are temporal (old vs. new revision).
- The faithfulness judge (NLI plus entity grounding) detects about 77% of audited hallucinations, so the hallucination rate is a lower bound.
- Ablations (3B, prompt variants, K sweep) use a 40-question subset.

## Data licence

Documents are English Wikipedia articles (CC BY-SA 4.0). Code is provided for educational use.
