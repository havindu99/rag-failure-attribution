"""Validate the hand-authored question set and resolve evidence snippets to character spans.

Input : data/qa_authoring/*.py  (each defines QA = [dict, ...])
Output: data/qa.jsonl

Validation rules (the script exits non-zero if any fails):
  * answerable / partial / conflicting: every evidence snippet must be found verbatim in its document
  * unanswerable / partial: every `absent_terms` regex must NOT occur anywhere in the corpus
    (this is how we *prove* the answer does not exist in the collection)
  * conflicting: every value's doc must exist and its `keys` must occur in that doc's text
"""
import importlib.util, json, pathlib, re, sys, collections
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rageval.corpus import load_documents, locate_span
from rageval.metrics import normalize

docs = {d.doc_id: d for d in load_documents()}
full = {d.doc_id: d.text.lower() for d in docs.values()}
qa, errors = [], []
for f in sorted((ROOT / "data" / "qa_authoring").glob("*.py")):
    spec = importlib.util.spec_from_file_location(f.stem, f)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    qa.extend(m.QA)

ids = collections.Counter(q["id"] for q in qa)
for i, c in ids.items():
    if c > 1: errors.append(f"duplicate id {i}")
out = []
for q in qa:
    t, qid = q["type"], q["id"]
    q.setdefault("evidence", []); q.setdefault("absent_terms", []); q.setdefault("values", [])
    spans = []
    for ev in q["evidence"]:
        d = docs.get(ev["doc_id"])
        if not d: errors.append(f"{qid}: unknown doc {ev['doc_id']}"); continue
        sp = locate_span(d, ev["snippet"])
        if not sp: errors.append(f"{qid}: snippet not found in {ev['doc_id']}: {ev['snippet'][:60]!r}"); continue
        spans.append({"doc_id": ev["doc_id"], "start": sp[0], "end": sp[1], "snippet": ev["snippet"],
                      "role": ev.get("role", "support")})
    q["evidence"] = spans
    if t in ("answerable", "partial", "conflicting") and not spans:
        errors.append(f"{qid}: needs evidence")
    for pat in q["absent_terms"]:
        hits = [k for k, v in full.items() if re.search(pat, v, re.I)]
        if hits: errors.append(f"{qid}: absent term {pat!r} FOUND in {hits[:3]}")
    if t == "conflicting":
        if len(q["values"]) < 2: errors.append(f"{qid}: conflicting needs >=2 values")
        for v in q["values"]:
            if v["doc_id"] not in docs: errors.append(f"{qid}: value doc missing {v['doc_id']}"); continue
            txt = " " + normalize(docs[v["doc_id"]].text) + " "
            if not any((" " + normalize(k) + " ") in txt for k in v["keys"]):
                errors.append(f"{qid}: value keys {v['keys']} not in {v['doc_id']}")
    out.append(q)

if errors:
    print("\n".join(errors)); print(f"\n{len(errors)} problems"); sys.exit(1)
(ROOT / "data" / "qa.jsonl").write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in out) + "\n", encoding="utf-8")
print("OK", len(out), dict(collections.Counter(q["type"] for q in out)))
