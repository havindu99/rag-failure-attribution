import sys, pathlib, re, subprocess, shutil, json
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "report"))
from docbuilder import Report
import ch_front, ch_system, ch_retrieval, ch_generation, ch_attribution, ch_discussion, ch_end, ch_back, ch_cases
FIG = ROOT / "results" / "figures"; OUT = ROOT / "report" / "RAG_Evaluation_Report.docx"
F = {p.stem: str(p) for p in FIG.glob("*.png")}
for k in list(F):
    if k.startswith("f01"): F["f01_architecture"] = F[k]
S = dict(n_docs=40, n_current=33, n_archived=7, n_chars=1185370, n_chunks900=1596, n_chunks400=3744, k=4, abstract=ch_end.ABSTRACT)

DECL = ["I declare that this report and the accompanying software are my own work for the individual task 'Build a small RAG system using a collection of public documents'. Sources of data, models and methods are acknowledged in the text and in the reference list. The documents used are public Wikipedia articles (CC BY-SA 4.0); the language models are open-weight models used locally.",
        "**AI assistance.** An AI assistant (Claude, Anthropic) was used during the project to help design and write code, run experiments and draft the report text. All experiments were executed and their outputs were stored in the repository; I reviewed the design, the results and the written analysis. This statement is included in line with the institution's policy on the disclosure of AI assistance.",
        "**Reproducibility.** Code, data, stored results and the report builder are available in the project repository (https://github.com/havindu99/rag-failure-attribution). Every figure and table in the report is generated from files under `results/`.",
        "Signature: ______________________________          Date: ____ December 2026"]

def build(pages=None):
    r = Report("Evaluating a Hybrid RAG System", "Retrieval, Generation and Failure Attribution",
               ["Individual Task Report", "", "Havindu Hesara", "Student ID: ____________________", "Course / Module: ____________________", "Lecturer: ____________________", "", "Submitted: December 2026 (deadline 18 December)"])
    r.declaration(DECL); r.toc()
    ch_front.abstract(r, S)
    ch_front.intro(r, S); ch_front.background(r, S)
    ch_system.system(r, S, F); ch_system.data(r, S, F); ch_system.method(r, S, F); ch_system.setup(r, S, F)
    ch_retrieval.retrieval(r, S, F); ch_generation.generation(r, S, F); ch_attribution.attribution(r, S, F)
    ch_discussion.limitations(r, S, F); ch_end.conclusion(r, S, F)
    ch_back.references(r); ch_back.appendix_questions(r, S); ch_back.appendix_prompt(r, S); ch_back.appendix_repo(r, S); ch_cases.cases(r, S, F)
    r.finalize(pages)
    r.save(str(OUT)); return r

MAP = pathlib.Path(__file__).with_name("page_map.json")
HAVE_TOOLS = all(shutil.which(t) for t in ("soffice", "pdfinfo", "pdftotext", "zip"))


def _save_map(p): MAP.write_text(json.dumps({"|".join(map(str, k)): v for k, v in p.items()}), encoding="utf-8")


def _load_map():
    if not MAP.exists(): return {}
    out = {}
    for k, v in json.loads(MAP.read_text(encoding="utf-8")).items():
        a, b = k.split("|", 1); out[(a, int(b) if b.isdigit() and a != "h" else b)] = v
    return out


def to_pdf():
    tmp = OUT.parent / "_t.docx"; shutil.copy(OUT, tmp); subprocess.run(["zip", "-qd", str(tmp), "*/"], capture_output=True)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT.parent), str(tmp)], capture_output=True)
    pdf = OUT.parent / "_t.pdf"; n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout).group(1))
    return [subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), "-layout", str(pdf), "-"], capture_output=True, text=True).stdout for i in range(1, n + 1)]

def norm(x): return re.sub(r"\s+", " ", x).strip()

if __name__ == "__main__":
    if not HAVE_TOOLS:          # e.g. Windows without LibreOffice/poppler: build the .docx using the stored page numbers
        build(_load_map()); print("saved", OUT, "(LibreOffice/poppler not found: page numbers taken from page_map.json; update the field in Word if needed)"); sys.exit(0)
    r = build()                                   # pass 1: layout without page numbers
    pg = to_pdf(); start = 4                      # first body page index (title, declaration, contents, lists)
    while start < len(pg) and "Abstract" not in pg[start][:300]: start += 1
    pages = {}
    for lv, t in r.heads:
        for i in range(start, len(pg)):
            if any(norm(l).startswith(norm(t)[:40]) for l in pg[i].splitlines() if l.strip()): pages[("h", t)] = i + 1; break
    for kind, n, t in r.caps:
        for i in range(start, len(pg)):
            if re.search(rf"(?m)^\s*{kind} {n}\. ", pg[i]): pages[(kind, n)] = i + 1; break
    _save_map(pages); build(pages)                # pass 2: same layout, with page numbers
    pg2 = to_pdf(); pdf = OUT.parent / "_t.pdf"; shutil.copy(pdf, OUT.with_suffix(".pdf")); (OUT.parent / "_t.docx").unlink(); pdf.unlink()
    print("saved", OUT, "pages:", len(pg2), "| headings located:", sum(1 for k in pages if k[0] == "h"), "/", len(r.heads))
