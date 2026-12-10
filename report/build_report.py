import sys, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "report"))
from docbuilder import Report
import ch_front, ch_system, ch_retrieval, ch_generation, ch_attribution, ch_discussion, ch_end, ch_back, ch_cases
FIG = ROOT / "results" / "figures"
F = {p.stem: str(p) for p in FIG.glob("*.png")}
for k in list(F):
    if k.startswith("f01"): F["f01_architecture"] = F[k]
S = dict(n_docs=40, n_current=33, n_archived=7, n_chars=1185370, n_chunks900=1596, n_chunks400=3744, k=4, abstract=ch_end.ABSTRACT)
r = Report("Evaluating a Hybrid RAG System", "Retrieval, Generation and Failure Attribution", ["Individual Task Report", "Sri Lanka", "November 2026"])
r.toc()
r.h("Abstract", 1); ch_front.abstract(r, S)
ch_front.intro(r, S); ch_front.background(r, S)
ch_system.system(r, S, F); ch_system.data(r, S, F); ch_system.method(r, S, F); ch_system.setup(r, S, F)
ch_retrieval.retrieval(r, S, F); ch_generation.generation(r, S, F); ch_attribution.attribution(r, S, F)
ch_discussion.limitations(r, S, F); ch_end.conclusion(r, S, F)
ch_back.references(r); ch_back.appendix_questions(r, S); ch_back.appendix_prompt(r, S); ch_back.appendix_repo(r, S); ch_cases.cases(r, S, F)
r.footer("RAG Evaluation Report"); out = ROOT / "report" / "RAG_Evaluation_Report.docx"; r.save(str(out)); print("saved", out)
