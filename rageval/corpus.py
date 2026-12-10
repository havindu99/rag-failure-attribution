"""Document loading and chunking.

Chunks keep character offsets into the source document. Gold relevance labels are defined as
*character spans* (evidence snippets) in the documents, so they stay valid when the chunking
strategy changes - this makes chunk-size ablations fair.
"""
from __future__ import annotations
import json, re, pathlib
from dataclasses import dataclass, asdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


@dataclass
class Document:
    doc_id: str
    title: str
    url: str
    revision_ts: str
    kind: str          # current | archived
    text: str

    @property
    def date(self) -> str:
        return self.revision_ts[:10]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    date: str
    start: int
    end: int
    text: str
    section: str = ""

    def to_dict(self):
        return asdict(self)


def load_documents(raw_dir: pathlib.Path = RAW) -> list[Document]:
    docs = []
    for p in sorted(pathlib.Path(raw_dir).glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        d["text"] = d["text"].replace("\xa0", " ")
        docs.append(Document(**{k: d[k] for k in Document.__dataclass_fields__}))
    return docs


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def _units(text: str):
    """Yield (start, end, section) for sentence-like units, tracking the current ## heading."""
    section, pos = "", 0
    for line in text.split("\n"):
        ls = pos
        pos += len(line) + 1
        if not line.strip():
            continue
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        last = 0
        for m in _SENT.finditer(line):
            yield ls + last, ls + m.start(), section
            last = m.end()
        yield ls + last, ls + len(line), section


def chunk_document(doc: Document, size: int = 900, overlap: int = 150) -> list[Chunk]:
    """Sentence-aware sliding window chunker (size/overlap in characters)."""
    units = [u for u in _units(doc.text) if u[1] > u[0]]
    chunks, i, n = [], 0, 0
    while i < len(units):
        j, length = i, 0
        while j < len(units) and (length == 0 or units[j][1] - units[i][0] <= size):
            j += 1
            length = units[j - 1][1] - units[i][0]
        s, e = units[i][0], units[j - 1][1]
        chunks.append(Chunk(f"{doc.doc_id}#{n}", doc.doc_id, doc.title, doc.date, s, e,
                            doc.text[s:e], units[i][2]))
        n += 1
        if j >= len(units):
            break
        # step back so consecutive chunks overlap by ~`overlap` chars
        k = j
        while k > i + 1 and units[j - 1][1] - units[k - 1][0] < overlap:
            k -= 1
        i = max(k, i + 1) if overlap > 0 else j
    return chunks


def build_chunks(docs: list[Document], size: int = 900, overlap: int = 150) -> list[Chunk]:
    out = []
    for d in docs:
        out.extend(chunk_document(d, size, overlap))
    return out


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def locate_span(doc: Document, snippet: str) -> tuple[int, int] | None:
    """Find a snippet in a document (whitespace-insensitive, case-sensitive). Returns char span."""
    idx = doc.text.find(snippet)
    if idx >= 0:
        return idx, idx + len(snippet)
    pat = r"\s+".join(re.escape(t) for t in snippet.split())
    m = re.search(pat, doc.text)
    return (m.start(), m.end()) if m else None
