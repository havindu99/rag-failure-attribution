# rageval — a small RAG system with a complete evaluation and failure-attribution harness

A self-contained retrieval-augmented-generation (RAG) system built on a collection of **public documents**
(40 Wikipedia articles about space exploration: 33 current + 7 archived revisions) and an evaluation suite that
measures **retrieval** (Precision@K, Recall@K, MRR, nDCG, relevant-document retrieval) and **generation**
(faithfulness, context relevance, answer correctness, hallucination rate) on **100 hand-built questions** in four
categories: *answerable*, *partially answerable*, *unanswerable* and *conflicting documents*.
The "advanced challenge" - deciding whether a failure originates in **retrieval or generation** - is answered with a
counterfactual (oracle-context) attribution protocol.

## Quick start
```bash
pip install -r requirements.txt
python scripts/01_fetch_corpus.py        # download the public documents (CC BY-SA 4.0, resumable)
python scripts/01b_sanitize_archived.py  # remove template-leaked future dates from archived revisions
python scripts/02_build_qa.py            # validate questions (proves evidence exists / absent terms are absent)
python scripts/03_retrieval_experiments.py
python scripts/04_generate.py --config hybrid_rerank --mode real      # also: naive, advanced; modes oracle, empty
python scripts/05_evaluate_generation.py --configs naive,hybrid_rerank,advanced
python scripts/06_make_figures.py
python -m rageval.cli "How many moons does Saturn have?"             # interactive demo
pytest -q                                                             # unit tests for the metrics
```
Local generator: Qwen2.5-1.5B/3B-Instruct GGUF (`models/`, downloaded from Hugging Face). To use a stronger LLM instead,
swap `LlamaCppGenerator` for `AnthropicGenerator` / `OpenAICompatGenerator` (see `rageval/generators.py`) and optionally
the `LLMJudge` in `rageval/judges.py`; every generation is cached on disk by prompt hash.

## Layout
| path | purpose |
|---|---|
| `rageval/corpus.py` | document loading, sentence-aware chunking with character offsets |
| `rageval/retrievers.py` | BM25, dense (bge-small), hybrid RRF, cross-encoder reranker |
| `rageval/rag.py` | pipeline, confidence gate, conflict detector (version + NLI signals) |
| `rageval/generators.py` | prompt, local/API generators, extractive baseline, abstention detector |
| `rageval/metrics.py` | pure metric functions (unit-tested) |
| `rageval/judges.py` | NLI judge (DeBERTa-v3) and optional LLM judge |
| `rageval/evaluate.py` | retrieval/generation metrics, error taxonomy, failure attribution |
| `data/qa_authoring/` | the 100 questions (source of truth); `data/qa.jsonl` is the validated build |
| `results/` | all CSV/JSON outputs and figures |

## Extensions (added later)
- `scripts/09_verification.py`: post-hoc verification layer (abstain on unsupported claims), alone and combined with the confidence gate -> `results/verification.json`.
- 3B model ablation on a 40-question subset: `python3 scripts/04_generate.py --model qwen3b --config hybrid_rerank --mode real --subset 10` (and `--mode oracle`), then `python3 scripts/05_evaluate_generation.py --model qwen3b --configs hybrid_rerank`.
- `app/demo_app.py`: Streamlit demo (`pip install streamlit`, then `streamlit run app/demo_app.py`).
- Report: `python3 report/build_report.py` (Appendix D = case studies, Sections 8.7 and 8.8 = ablation and verification).
- Prompt variants (`--prompt base|strict|fewshot`) and K sweeps (`--k`) in `scripts/04_generate.py`; `scripts/10_ablations.py` summarises them -> `results/ablations.json` (report Section 8.9). `python run_all.py --steps ablations`.
