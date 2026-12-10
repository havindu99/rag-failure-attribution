import sys, json, re, pathlib
pats = sys.argv[1:]
docs = {p.stem: json.loads(p.read_text(encoding="utf-8"))["text"].replace("\xa0", " ") for p in pathlib.Path("data/raw").glob("*.json")}
for pat in pats:
    hits = {k: len(re.findall(pat, v, re.I)) for k, v in docs.items()}
    hits = {k: v for k, v in hits.items() if v}
    print(f"{pat!r:45s} -> {hits if hits else 'ABSENT'}")
