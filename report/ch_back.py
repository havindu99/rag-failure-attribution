import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]

REFS = [
 "Barnett, S., Kurniawan, S., Thudumu, S., Brannelly, Z., & Abdelrazek, M. (2024). Seven failure points when engineering a retrieval augmented generation system. Proceedings of CAIN 2024.",
 "Chen, J., Lin, H., Han, X., & Sun, L. (2024). Benchmarking large language models in retrieval-augmented generation. Proceedings of AAAI 2024.",
 "Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. Proceedings of SIGIR 2009.",
 "Cuconasu, F., Trappolini, G., Siciliano, F., et al. (2024). The power of noise: Redefining retrieval for RAG systems. Proceedings of SIGIR 2024.",
 "Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023). RAGAS: Automated evaluation of retrieval augmented generation. arXiv:2309.15217.",
 "Gao, Y., Xiong, Y., Gao, X., et al. (2023). Retrieval-augmented generation for large language models: A survey. arXiv:2312.10997.",
 "He, P., Liu, X., Gao, J., & Chen, W. (2021). DeBERTa: Decoding-enhanced BERT with disentangled attention. ICLR 2021.",
 "Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. ACM Transactions on Information Systems, 20(4), 422–446.",
 "Ji, Z., Lee, N., Frieske, R., et al. (2023). Survey of hallucination in natural language generation. ACM Computing Surveys, 55(12).",
 "Karpukhin, V., Oğuz, B., Min, S., et al. (2020). Dense passage retrieval for open-domain question answering. Proceedings of EMNLP 2020.",
 "Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. Advances in Neural Information Processing Systems 33.",
 "Liu, N. F., Lin, K., Hewitt, J., et al. (2023). Lost in the middle: How language models use long contexts. Transactions of the ACL, 12.",
 "Nogueira, R., & Cho, K. (2019). Passage re-ranking with BERT. arXiv:1901.04085.",
 "Qwen Team. (2024). Qwen2.5 technical report. arXiv:2412.15115.",
 "Rajpurkar, P., Jia, R., & Liang, P. (2018). Know what you don't know: Unanswerable questions for SQuAD. Proceedings of ACL 2018.",
 "Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. Foundations and Trends in Information Retrieval, 3(4), 333–389.",
 "Saad-Falcon, J., Khattab, O., Potts, C., & Zaharia, M. (2023). ARES: An automated evaluation framework for retrieval-augmented generation systems. arXiv:2311.09476.",
 "Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models. NeurIPS Datasets and Benchmarks.",
 "Voorhees, E. M. (1999). The TREC-8 question answering track report. Proceedings of TREC-8.",
 "Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2023). C-Pack: Packaged resources to advance general Chinese embedding. arXiv:2309.07597 (BGE models).",
 "Xu, R., Qi, Z., Guo, Z., et al. (2024). Knowledge conflicts for LLMs: A survey. Proceedings of EMNLP 2024.",
 "Wikipedia contributors. English Wikipedia (CC BY-SA 4.0). https://en.wikipedia.org (articles listed in Appendix A.2).",
]

def references(r):
    r.h("References", 1)
    for i, t in enumerate(REFS, 1):
        p = r.p(f"[{i}]  {t}"); p.paragraph_format.left_indent = __import__("docx").shared.Cm(.8); p.paragraph_format.first_line_indent = __import__("docx").shared.Cm(-.8)

def appendix_questions(r, S):
    r.h("Appendix A  The Question Set and Document List", 1)
    r.h("A.1  All 100 questions", 2)
    r.p("Type codes: ANS = answerable, PAR = partially answerable, UNA = unanswerable, CON = conflicting. For conflicting questions the gold answer is the newest value; the older value is shown in brackets.")
    qs = [json.loads(l) for l in open(ROOT / "data" / "qa.jsonl", encoding="utf-8")]
    code = {"answerable": "ANS", "partial": "PAR", "unanswerable": "UNA", "conflicting": "CON"}
    rows = []
    for q in qs:
        g = q["gold_answer"] if q["type"] != "unanswerable" else "(not in the documents)"
        rows.append([q["id"], code[q["type"]], q["question"], g])
    r.table(["ID", "Type", "Question", "Gold answer"], rows, [1.5, 1.1, 7.4, 6.0], font=7.5, align_num=False)
    r.h("A.2  Document list", 2)
    docs = sorted(pathlib.Path(ROOT / "data" / "raw").glob("*.json"))
    rows = []
    for p in docs:
        d = json.loads(p.read_text(encoding="utf-8")); rows.append([d["doc_id"], d["title"], d["kind"], d["revision_ts"][:10], f"{len(d['text']):,}"])
    r.table(["doc_id", "Title", "Kind", "Revision date", "Chars"], rows, [4.6, 5.6, 1.8, 2.4, 1.6], font=7.5, align_num=False)

def appendix_prompt(r, S):
    from rageval.generators import SYSTEM_PROMPT
    r.h("Appendix B  Prompts and Judges", 1)
    r.h("B.1  Generation prompt", 2)
    r.code(SYSTEM_PROMPT)
    r.p("The user message has the form:")
    r.code("Context passages:\n[1] (source: <title>, version date: <date>)\n<chunk text>\n\n[2] ...\n\nQuestion: <question>\nAnswer:")
    r.h("B.2  Conflict note inserted when the detector fires", 2)
    r.code("Warning: the passages below come from different versions of the same source and may contain\noutdated or conflicting facts. Prefer the most recent version date, and mention the older value.")
    r.h("B.3  Optional LLM judge prompt (not used for the reported numbers)", 2)
    r.code("You are grading a RAG system. Context passages: ... Question: ... Gold answer: ... System answer: ...\nReturn JSON only: {\"faithful\": true|false, \"correct\": true|false, \"unsupported_claims\": [..]}")

def appendix_repo(r, S):
    r.h("Appendix C  Repository Structure and Reproduction", 1)
    r.code("""rag-eval/
  README.md  requirements.txt
  rageval/            corpus.py  retrievers.py  rag.py  generators.py  metrics.py
                      judges.py  evaluate.py  qa.py  cli.py
  scripts/            01_fetch_corpus.py  01b_sanitize_archived.py  02_build_qa.py
                      03_retrieval_experiments.py  04_generate.py
                      05_evaluate_generation.py  06_make_figures.py  07_analysis.py
  data/               raw/*.json (documents)  qa_authoring/*.py  qa.jsonl  sanitize_log.json
  results/            retrieval_*.csv  gen/*.jsonl  gen_eval_*.csv  figures/*.png
  tests/              test_metrics.py (8 unit tests)
  report/             report generator""")
    r.p("Reproduction (about three hours on a 2-core CPU, dominated by embedding and LLM inference):")
    r.code("""pip install -r requirements.txt
python scripts/01_fetch_corpus.py && python scripts/01b_sanitize_archived.py
python scripts/02_build_qa.py
python scripts/03_retrieval_experiments.py
python scripts/04_generate.py --config hybrid_rerank --mode real
python scripts/04_generate.py --config hybrid_rerank --mode oracle
python scripts/04_generate.py --config hybrid_rerank --mode empty --types unanswerable
python scripts/04_generate.py --config naive --mode real
python scripts/04_generate.py --config advanced --mode real
python scripts/05_evaluate_generation.py --configs naive,hybrid_rerank,advanced
python scripts/07_analysis.py && python scripts/06_make_figures.py
python -m rageval.cli "How many moons does Saturn have?"
pytest -q""")
    r.p("To replace the local model by a hosted LLM, instantiate `AnthropicGenerator('claude-haiku-5-5')` or `OpenAICompatGenerator(...)` in `scripts/04_generate.py`; all other code is unchanged. `LLMJudge` in `rageval/judges.py` gives an LLM-based faithfulness/correctness verdict to compare against the NLI judge.")
