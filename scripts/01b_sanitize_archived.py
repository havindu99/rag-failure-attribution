"""Data-quality fix: Wikipedia's parse API evaluates *templates* at render time, so a 2013 revision can
contain auto-updated phrases like "as of 8 October 2026". Such leaks would create FALSE conflicts inside one
old document. This script removes sentences in archived docs that mention a year >= (revision year + 5)
together with an 'as of' / counting template. Removed sentences are logged to data/sanitize_log.json."""
import json, re, pathlib
RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
log = {}
for p in sorted(RAW.glob("*_20??.json")):
    d = json.loads(p.read_text(encoding="utf-8")); ry = int(d["revision_ts"][:4]); removed = []
    out_lines = []
    for line in d["text"].split("\n"):
        # split into sentences, drop leaked ones
        parts = re.split(r"(?<=[.!?])\s+", line)
        keep = []
        for s in parts:
            years = [int(y) for y in re.findall(r"\b(20[0-3]\d)\b", s)]
            if years and max(years) >= ry + 5 and re.search(r"as of|\(\d{4}-\d{2}|\bage\b|\d+ years", s, re.I) or \
               (years and max(years) >= 2024):
                removed.append(s)
            else:
                keep.append(s)
        out_lines.append(" ".join(keep))
    if removed:
        d["text"] = "\n".join(out_lines)
        d["sanitized_removed_sentences"] = len(removed)
        p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        log[p.stem] = removed
json.dump(log, open(RAW.parent / "sanitize_log.json", "w", encoding="utf-8"), indent=1)
print({k: len(v) for k, v in log.items()})
