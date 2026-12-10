import sys, json, re, pathlib
# usage: grep_doc.py doc_id regex [context]
doc, pat = sys.argv[1], sys.argv[2]; ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 110
t = json.loads(pathlib.Path(f"data/raw/{doc}.json").read_text(encoding="utf-8"))["text"].replace("\xa0"," ")
for m in list(re.finditer(pat, t, re.I))[:4]:
    print(f"[{doc}] ...{t[max(0,m.start()-ctx):m.end()+ctx]!r}")
