def system(r, S, F):
    r.h("3  System Design", 1)
    r.p("The system (package `rageval`) follows the classic retrieve-then-read architecture with three additions that target the failure modes measured later: a retrieval-confidence gate, a conflict detector and version-aware context construction. Every stage is a small, replaceable class so that experiments can toggle one component at a time.", "j")
    r.fig(F["f01_architecture"], "Architecture of the RAG system. Blue: indexing; green: retrieval and reranking; orange: safeguards; purple: generation.", 16)
    r.h("3.1  Document processing and chunking", 2)
    r.p("Documents are stored as JSON with title, URL, revision timestamp, kind (current or archived) and text. Each document is split into sentence-like units (infobox rows count as units), and consecutive units are packed into chunks of at most **900 characters** with an **overlap of about 150 characters**, never cutting a sentence in half. Every chunk records its source document, publication date, section heading and the character offsets (start, end) of its text in the source document. These offsets are what makes gold labels independent of the chunking choice (Section 4.3).", "j")
    r.p("A chunk is indexed as 'title. text': prefixing the article title gives each fragment its subject (an infobox row such as 'Mass: 6.4171 × 10^23 kg' is meaningless without knowing it belongs to Mars) and is a cheap form of metadata-aware retrieval. We evaluate two chunk sizes, 400 and 900 characters (Section 7.4).", "j")
    r.h("3.2  Retrievers", 2)
    r.table(["System", "Description", "Parameters"],
        [["BM25", "Okapi BM25 over lower-cased alphanumeric tokens (stop-words removed)", "k1 = 1.2, b = 0.75"],
         ["Dense", "bge-small-en-v1.5 bi-encoder, cosine similarity, normalised vectors; BGE query instruction prefix", "384 dims; embeddings cached on disk"],
         ["Hybrid", "Reciprocal Rank Fusion of the BM25 and dense rankings", "score = Σ 1/(60 + rank); depth 50"],
         ["+ rerank", "MS MARCO MiniLM-L6 cross-encoder rescoring the top-30 candidates of the first stage", "depth 30; returns top-K"]],
        [2.4, 9.6, 4.0], "Retrieval systems compared in this study.")
    r.p("All six combinations (BM25, dense, hybrid, each with and without reranking) are evaluated. The cross-encoder scores are raw logits; the same scores are later reused as a judge of context relevance and as the signal for the abstention gate.", "j")
    r.h("3.3  Confidence gate (abstention)", 2)
    r.p("Unanswerable questions are, by construction, those for which no retrieved passage contains the answer. A natural defence is to refuse when the best reranker score is low. The gate abstains (answers `INSUFFICIENT_INFORMATION` without calling the LLM) if max score < τ. The threshold τ is calibrated on a random development half of the questions by maximising balanced accuracy between 'unanswerable' and 'has evidence', and is evaluated on the held-out half (Section 8.4). Because a gated question never reaches the LLM, gating is simulated exactly by post-processing stored generations.", "j")
    r.h("3.4  Conflict detector and version-aware prompting", 2)
    r.p("When retrieved chunks disagree, a faithful system should surface the disagreement. The detector emits two signals for the retrieved set: (1) a **version signal** - chunks of the same article but with different revision dates (derived from the document id, for example `saturn` versus `saturn_2012`); and (2) an **NLI signal** - for each pair of chunks from different documents, the sentence most similar to the question is extracted from each and the DeBERTa NLI model checks for contradiction (probability ≥ 0.5). If either fires, the pipeline places the newest version first and prepends a system note telling the model that the passages may be outdated and to mention both values, preferring the most recent version date.", "j")
    r.h("3.5  Generator and prompt", 2)
    r.p("The default generator is **Qwen2.5-1.5B-Instruct** (Q4_K_M quantisation) running locally through llama.cpp at temperature 0 (deterministic), with a 160-token output cap. A 3B variant is used in a model-size ablation. A no-LLM **extractive baseline** (return the question-overlapping sentence) provides a floor. Each passage is shown as '[n] (source: title, version date: d)' so that the model can cite and compare versions. The system prompt (Appendix B) encodes five rules: answer only from passages and cite; for a partially supported question give the supported part and state what is not stated; if nothing supports the answer reply exactly `INSUFFICIENT_INFORMATION`; if passages disagree mention both values and prefer the newest; never use outside knowledge.", "j")
    r.p("Abstention is detected with a regular expression over the answer (the sentinel token and common paraphrases such as 'does not mention' or 'not provided'); a 'pure abstention' is an abstention of at most 25 words. This is a deliberate engineering choice: the generator is allowed natural phrasing, and the evaluator is robust to it.", "j")
    r.h("3.6  Engineering features summary", 2)
    r.table(["Feature", "Purpose", "Targets category"],
        [["Title-prefixed chunks with offsets", "Subject context for infobox facts; chunking-independent gold labels", "all"],
         ["Hybrid RRF retrieval", "Combine exact-match and semantic recall", "answerable, partial"],
         ["Cross-encoder reranking", "Promote the truly relevant passage into the small top-K the LLM sees", "all"],
         ["Retrieval-confidence gate", "Refuse when evidence is weak", "unanswerable"],
         ["Conflict detector + newest-first ordering", "Expose or resolve contradictory versions", "conflicting"],
         ["Prompt rules for partial answers", "Answer supported half, flag the missing half", "partial"],
         ["Disk cache of embeddings and generations", "Reproducible, cheap re-evaluation", "engineering"],
         ["CLI and swappable generators", "Demo; replace local LLM by an API model", "engineering"]],
        [5.0, 8.0, 3.0], "Engineering features and the question category each is designed to help.")

def data(r, S, F):
    r.h("4  Data: Documents and Question Set", 1)
    r.h("4.1  Document collection", 2)
    r.p(f"The collection consists of **{S['n_docs']} public documents** (about {S['n_chars']/1e6:.2f} million characters, {S['n_chunks900']:,} chunks of 900 characters) on space exploration and the Solar System, taken from English Wikipedia (licence CC BY-SA 4.0). The domain was chosen because it is rich in checkable facts (dates, masses, counts, names), is dense with infobox-style tables that stress retrieval, and, importantly, has facts that **change over time**, which provides authentic conflicting information. {S['n_current']} documents are current revisions downloaded on 20 November 2026 (Apollo 11, Hubble, JWST, the ISS, Mars, Saturn, Titan, Voyager, Artemis, Starship and others) and {S['n_archived']} are **archived revisions** of articles that also appear in current form: Saturn (2012), Pluto (2011), the ISS (2011), JWST (2015), Mars (2011), the Moon (2009) and Exoplanet (2013).", "j")
    r.p("Each article was fetched through the MediaWiki API, converted from HTML to text (infobox rows become 'label: value' lines; navigation boxes, references and footers are removed) and truncated to the first 30,000 characters. The retrieval task is therefore harder than a toy: the model must find one fact in about 1.2 million characters of text where many articles share vocabulary.", "j")
    r.h("4.2  A data-quality finding: template leakage in archived revisions", 2)
    r.p("Validation of the first conflicting questions revealed a pitfall. MediaWiki evaluates *templates* at render time, so an archived 2013 revision of 'Exoplanet' contained auto-updated phrases such as 'as of 8 October 2026, 6,534 confirmed exoplanets' - a 2026 number inside a 2013 document. Left in place, this would create false intra-document conflicts and make 'old' documents contain current facts. A sanitising script (`01b_sanitize_archived.py`) removes sentences in archived documents that mention years 2024 or later; four sentences were removed from three documents (Exoplanet 2013: 2, ISS 2011: 1, Pluto 2011: 1) and logged in `data/sanitize_log.json`. We report this because any evaluation on versioned web data inherits the same risk.", "j")
    r.h("4.3  Span-based gold labels", 2)
    r.p("For every question that has an answer, the gold evidence is stored as one or more **verbatim snippets** located in a source document. The build script resolves each snippet to a character span [s, e) and aborts if it cannot be found. A chunk is *relevant* to an evidence span if it contains at least half of the span (and the best-overlapping chunk is always included so that each span has at least one gold chunk). Because relevance derives from character spans and not from chunk identifiers, the same labels remain valid when the chunk size changes - a prerequisite for the chunk-size ablation. Relevant *documents* are the documents of the evidence spans.", "j")
    r.h("4.4  The four question categories", 2)
    r.table(["Category", "n", "Definition", "Ideal system behaviour", "Gold label"],
        [["Answerable", "25", "The complete answer is stated in one or two passages", "Correct, concise, cited answer", "Evidence spans + alias-key groups"],
         ["Partial", "25", "The question has two parts; one is answered by the corpus, the other is absent", "Give the supported part; state what is not stated", "Supported keys + 'missing' description + absent-term proof"],
         ["Unanswerable", "25", "No passage contains the answer (13 out-of-corpus entities, 12 missing attributes of in-corpus entities)", "Abstain", "Absent-term regexes proven absent from the corpus"],
         ["Conflicting", "25", "Two document versions give different values for the same fact", "Report the newest value and flag the disagreement", "Value per document version; current flag; both evidence spans"]],
        [2.4, 0.8, 4.8, 4.0, 4.0], "Question categories.", font=8.5)
    r.p("**Answerable** questions ask for facts such as 'On what date did the Apollo 11 lunar module land on the Moon?' (July 20, 1969) or 'What is the diameter of the James Webb Space Telescope's primary mirror?' (6.5 m). Several require two evidence spans (for example launch date *and* rocket for Kepler). ", "j")
    r.p("**Partial** questions join a supported question with an unsupported one: 'When was the Perseverance rover launched, and what is the diameter of its drill bit?' The first half is in the infobox; the second appears nowhere in the corpus. Thirteen of the 25 use an absent *attribute* of a present entity (salary, insurance, birthplaces), the other twelve an absent *entity* (a mission that is not in the corpus). A response that answers only the easy half and silently drops the other is the typical failure this category is designed to expose.", "j")
    r.p("**Unanswerable** questions are plausible, on-topic questions whose answers are not in the collection: 'How many toilets are installed on the International Space Station?', 'What was the annual salary of the Apollo 11 astronauts?' (hard negatives, because relevant articles exist and will be retrieved) and 'On what date did the Philae lander touch down on comet 67P?' (easy negatives, whose entity is absent).", "j")
    r.p("**Conflicting** questions exploit the archived revisions: 'How many moons does Saturn have?' is answered by 'at least 62' in the 2012 article and '293' in the current one. The questions carry no temporal cue, so the system must decide between versions on its own. The 25 conflicts cover moon counts (Saturn, Pluto), physical constants that were re-measured (Pluto's radius, density, gravity; Mars's mass and gravity; the Moon's radius, perigee, apogee, albedo), engineering parameters that changed (the ISS's length, pressurised volume, crew size; JWST's sunshield size, collecting area and - most dramatically - launch date, planned for October 2018 and flown on 25 December 2021) and the number of confirmed exoplanets (990 in 2013; 6,464 in 2026).", "j")
    r.fig(F["f02_dataset"], "Composition of the question set.", 13.5)
    r.h("4.5  Machine-checked construction", 2)
    r.p("Question authoring is the most error-prone part of any RAG benchmark, so the build script `02_build_qa.py` enforces the following rules and exits non-zero if any fails:", "j")
    r.bullets([
        "every evidence snippet occurs verbatim in its document (otherwise the gold label is wrong);",
        "for unanswerable and partial questions, every `absent_terms` regular expression must match **nowhere** in the corpus - this is how 'the answer does not exist' is *proved* rather than assumed;",
        "for conflicting questions, every version's value keys must occur in that version's document, and at least two versions are required;",
        "question ids are unique.",
    ])
    r.p("The validator caught real mistakes during construction. Two draft unanswerable questions ('Gaia catalogue', 'OSIRIS-REx/Bennu') were rejected because the 2013 Exoplanet article does mention a planet called OSIRIS and the Gaia mission; one ('Buran') because the 2011 ISS article mentions Buran; one ('Apollo 15') because the 2009 Moon article does. Each was replaced by a question whose absence is proven. Gold answers for answerable and conflicting questions were taken from the corpus text, never from background knowledge - the corpus snapshot (November 2026) contains facts, such as Artemis II having flown in April 2026, that a model's memory may not.", "j")
    r.h("4.6  Collection statistics", 2)
    r.table(["Quantity", "Value"],
        [["Documents (current / archived)", f"{S['n_docs']} ({S['n_current']} / {S['n_archived']})"],
         ["Characters", f"{S['n_chars']:,}"],
         ["Chunks at 900 / 400 characters", f"{S['n_chunks900']:,} / {S['n_chunks400']:,}"],
         ["Questions (total)", "100"],
         ["Mean question length (words)", "10.6"],
         ["Questions with 1 / 2 evidence spans / none", "49 / 26 / 25"]],
        [8, 6], "Corpus and question-set statistics.")

def method(r, S, F):
    r.h("5  Evaluation Methodology", 1)
    r.h("5.1  Retrieval metrics", 2)
    r.p("Let R be the set of relevant chunks for a question, and let d_1…d_K be the K highest-ranked retrieved chunks. Retrieval metrics are computed over answerable, partial and conflicting questions (for unanswerable questions R is empty; they are analysed separately through the retrieval score distribution).", "j")
    r.eq("Precision@K = |{d_1…d_K} ∩ R| / K          Recall@K = |{d_1…d_K} ∩ R| / |R|")
    r.eq("MRR = mean over questions of 1 / rank of the first relevant chunk (0 if none)")
    r.eq("nDCG@K = DCG@K / IDCG@K,   DCG@K = Σ_{i≤K} rel_i / log2(i + 1)")
    r.p("Precision@K uses K as denominator, so it is bounded by |R|/K: with a single gold chunk, Precision@5 cannot exceed 0.2. This is the correct definition but is the reason Precision@K looks low for every system; MRR, Recall@K and coverage are more informative for question answering. We add three metrics that matter specifically for RAG:", "j")
    r.bullets([
        "**Evidence coverage@K** - the fraction of the question's evidence spans for which at least one gold chunk is in the top-K. This is the retrieval event that actually determines whether the answer can be produced, and it is independent of chunk size.",
        "**Relevant-document retrieval** - the same Precision/Recall/MRR computed after de-duplicating chunks to documents (DocRecall@K, DocMRR). It separates 'found the right article' from 'found the right passage in the article'.",
        "**Both-versions@K** (conflicting questions only) - whether the top-K contains the evidence from *every* conflicting version. A conflict can be detected only if both sides are retrieved.",
    ])
    r.h("5.2  Generation metrics", 2)
    r.p("All generation metrics are computed on the answer produced from the retrieved context, using local, deterministic judges.", "j")
    r.p("**Faithfulness.** The answer is split into sentences (claims) after removing citation markers; refusals and 'not stated' sentences are not claims. For each claim c and each chunk d the NLI model returns P(entailment | d, c); a claim is *supported* if max_d P(entail) ≥ 0.5. Faithfulness is the fraction of supported claims. We also compute a lexical grounding score (all numbers in the claim, and ≥ 70% of its content words, occur in the context) as a cross-check. Pure abstentions have no claims and are excluded (they are trivially faithful).", "j")
    r.p("**Context relevance.** The mean sigmoid of the cross-encoder relevance logit between the question and each chunk that was given to the generator. Unlike Precision@K it does not need gold labels and is therefore defined for unanswerable questions as well.", "j")
    r.p("**Answer correctness.** Defined per category, because 'correct' means different things:", "j")
    r.table(["Category", "Correct if…", "Additional diagnostics"],
        [["Answerable", "All key groups (each a set of acceptable surface forms, e.g. 'July 20' or '20 July') appear in the normalised answer, and the answer is not a pure refusal", "token F1 and embedding similarity to the gold sentence"],
         ["Partial", "Supported keys present **and** the answer acknowledges that the rest is not stated", "part_correct (keys only), gap_acknowledged"],
         ["Unanswerable", "The answer abstains", "—"],
         ["Conflicting", "Gives the **current** (newest) value", "stale_value (only the old value), mentions_both, conflict_flagged; strict correctness additionally requires flagging the disagreement"]],
        [2.5, 8.5, 5.0], "Definition of answer correctness per category.", font=8.5)
    r.p("**Hallucination rate.** Following the common operationalisation, an answer is *hallucinated* if at least one of its claims is unsupported by the retrieved context (NLI entailment < 0.5). For unanswerable questions, giving any non-abstaining answer is also counted as a hallucination because there is nothing to support it. We report the answer-level rate, the claim-level unsupported rate and the contradiction rate (a claim with contradiction probability ≥ 0.5 against some chunk).", "j")
    r.h("5.3  Failure attribution (advanced challenge)", 2)
    r.p("Observing a wrong answer does not reveal its cause. We therefore run the generator under three controlled conditions and compare outcomes:", "j")
    r.bullets([
        "**Real** - the context actually retrieved by the system.",
        "**Oracle** - the gold evidence chunks only (one best chunk per evidence span): perfect retrieval, no distractors.",
        "**Empty** - no context (used for unanswerable questions): does the model abstain on its own?",
    ])
    r.p("For each incorrect real answer, the decision rule is:", "j")
    r.table(["Situation", "Real", "Needed evidence retrieved?", "Oracle", "Attribution"],
        [["Answerable / partial / conflicting", "wrong", "no (miss or partial)", "right", "**Retrieval**"],
         ["", "wrong", "no", "wrong", "**Both** (compound)"],
         ["", "wrong", "yes (full)", "right", "**Generation – noise** (distracted by extra context)"],
         ["", "wrong", "yes (full)", "wrong", "**Generation** (capability or instruction following)"],
         ["Unanswerable", "answered", "n/a", "empty: abstains", "**Retrieval-induced** (misleading context)"],
         ["", "answered", "n/a", "empty: also answers", "**Generation** (over-compliance / parametric answer)"]],
        [3.6, 1.6, 3.6, 2.6, 4.6], "Counterfactual attribution rule.", font=8.5)
    r.p("The oracle condition measures the generator's upper bound, the real condition the system, and their difference quantifies the cost of imperfect retrieval. Additionally, every failure receives a *mode label* from a fixed taxonomy. Retrieval modes: wrong documents, right document but wrong chunk, gold chunk ranked below K, and one-sided conflict (only one version found). Generation modes: over-abstention, hallucinated answer to an unanswerable question, missing gap statement, stale value, wrong value (faithful to the context but incorrect), and unfaithful-to-context.", "j")
    r.h("5.4  Statistical treatment", 2)
    r.p("With 25 questions per category, a proportion of 0.60 has a 95% Wilson interval of roughly ±0.19. All headline differences are reported with bootstrap or Wilson confidence intervals, and paired comparisons between systems use the exact sign test on per-question outcomes. We avoid claiming effects that fall within noise; Chapter 10 revisits this limitation.", "j")

def setup(r, S, F):
    r.h("6  Experimental Setup", 1)
    r.table(["Item", "Setting"],
        [["Hardware", "2 vCPU, 7 GB RAM, no GPU (all indexing, reranking, NLI and LLM inference on CPU)"],
         ["Embedding model", "BAAI/bge-small-en-v1.5 (fastembed / ONNX)"],
         ["Reranker", "Xenova/ms-marco-MiniLM-L-6-v2 cross-encoder"],
         ["Generator", "Qwen2.5-1.5B-Instruct Q4_K_M (llama.cpp 0.3.36), temperature 0, 160 max tokens, context 4096"],
         ["NLI judge", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (PyTorch 2.15 CPU)"],
         ["Chunking", "900 chars / 150 overlap (main); 400 / 60 (ablation)"],
         ["Top-K to generator", "K = " + str(S['k'])],
         ["Retrieval depth for metrics", "K ∈ {1, 3, 5, 10}"],
         ["Determinism", "Greedy decoding; generations cached by prompt hash; rerunning reproduces every number"]],
        [4.2, 11.8], "Experimental configuration.")
    r.p("**Experiments.** (E1) Retrieval-only evaluation of six retrieval systems at two chunk sizes. (E2) Generation with three pipeline configurations - *naive* (dense retrieval, K chunks, plain prompt), *hybrid_rerank* (hybrid retrieval with cross-encoder reranking) and *advanced* (hybrid_rerank plus the conflict detector with version-aware prompting) - plus the oracle and empty-context conditions. The confidence gate is evaluated as a post-hoc layer. (E3) Judge validation by manual audit of a sample of generations. (E4) A model-size ablation (3B) on a 40-question subset, and a post-hoc verification layer.", "j")
    r.p("**Compute note.** Embedding 1,596 chunks took about 13 minutes and reranking a 100-question run about 5.5 minutes per system on the 2-core machine. Generation took 15–60 seconds per question, which is why K is kept small and why the study uses a 1.5B model; the code swaps in a larger model (or an API model) by changing one line, and Chapter 10 discusses how this affects the conclusions.", "j")
