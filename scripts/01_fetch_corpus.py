"""Download the public document collection (Wikipedia articles, CC BY-SA 4.0).

Two kinds of documents are fetched:
  * "current" articles (live version at download time)
  * "archived" article revisions from years ago. These are deliberately added so that the
    collection contains REAL, naturally occurring conflicting information
    (e.g. the number of known Saturn moons changed from 62 to 146 to 274).

Output: data/raw/<doc_id>.json  with fields {doc_id,title,url,revision_ts,kind,text}
"""
import json, re, sys, time, pathlib
import requests
from bs4 import BeautifulSoup

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "rag-eval-student-project/1.0 (educational use)"}
MAX_CHARS = 30000

CURRENT = [
    "Solar System", "Mars", "Jupiter", "Saturn", "Titan (moon)", "Europa (moon)", "Moon",
    "Apollo program", "Apollo 11", "Voyager program", "Voyager 1", "Hubble Space Telescope",
    "James Webb Space Telescope", "International Space Station", "Curiosity (rover)",
    "Perseverance (rover)", "Exoplanet", "Kepler space telescope", "Pluto", "New Horizons",
    "Cassini–Huygens", "Sputnik 1", "Yuri Gagarin", "Space Shuttle", "Starship (spacecraft)",
    "Artemis program", "Chandrayaan-3", "Neptune", "Uranus", "Venus", "Mercury (planet)",
    "Ceres (dwarf planet)", "Halley's Comet",
]
# (title, timestamp) -> archived revision closest BEFORE the timestamp
ARCHIVED = [
    ("Saturn", "2013-01-01T00:00:00Z"),
    ("Exoplanet", "2014-01-01T00:00:00Z"),
    ("Pluto", "2012-01-01T00:00:00Z"),
    ("International Space Station", "2012-01-01T00:00:00Z"),
    ("James Webb Space Telescope", "2016-01-01T00:00:00Z"),
    ("Mars", "2012-01-01T00:00:00Z"),
    ("Moon", "2010-01-01T00:00:00Z"),
]
STOP_HEADINGS = {"references", "see also", "external links", "notes", "further reading",
                 "bibliography", "footnotes", "citations", "sources"}


def slug(t):
    return re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")


def clean_html(html):
    soup = BeautifulSoup(html, "html.parser")
    for sel in ["style", "script", "sup.reference", ".mw-editsection", ".navbox", ".metadata",
                ".hatnote", ".reflist", ".mw-empty-elt", "table.sidebar", ".thumbcaption .magnify",
                "figure", ".gallery", ".noprint", ".portal", ".sistersitebox", ".vertical-navbox"]:
        for el in soup.select(sel):
            el.decompose()
    out = []
    root = soup.find("div", class_="mw-parser-output") or soup
    # infobox -> "label: value" lines (contains many key facts)
    for ib in root.select("table.infobox"):
        for tr in ib.select("tr"):
            th, td = tr.find("th"), tr.find("td")
            if th and td:
                k = th.get_text(" ", strip=True)
                v = td.get_text(" ", strip=True)
                if k and v:
                    out.append(f"{k}: {v}")
        ib.decompose()
    for el in root.find_all(["h2", "h3", "h4", "p", "li"], recursive=True):
        if el.name in ("h2", "h3", "h4"):
            h = el.get_text(" ", strip=True)
            if h.lower() in STOP_HEADINGS:
                break
            out.append("\n## " + h)
        else:
            if el.find_parent(["table", "nav"]):
                continue
            t = el.get_text(" ", strip=True)
            if len(t) > 25:
                out.append(t)
    text = "\n".join(out)
    text = re.sub(r"\[\s*(?:\d+|[a-z]|citation needed|note \d+)\s*\]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def get(params):
    for attempt in range(8):
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=40)
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 15 * (attempt + 1)))
                print("429, waiting", wait, file=sys.stderr)
                time.sleep(min(wait, 90))
                continue
            r.raise_for_status()
            time.sleep(1.5)  # be polite to the API
            return r.json()
        except requests.RequestException as e:
            print("retry", attempt, e, file=sys.stderr)
            time.sleep(3 + attempt * 3)
    raise RuntimeError("API failed")


def fetch_current(title):
    # one request per document (the API is heavily rate-limited); the revision timestamp of a
    # "current" document is simply the download date.
    j = get({"action": "parse", "page": title, "prop": "text|revid", "format": "json",
             "redirects": 1, "formatversion": 2})
    ts = time.strftime("%Y-%m-%dT00:00:00Z", time.gmtime())
    return j["parse"]["title"], j["parse"]["revid"], ts, clean_html(j["parse"]["text"])


def fetch_archived(title, ts):
    j = get({"action": "query", "prop": "revisions", "titles": title, "rvlimit": 1,
             "rvstart": ts, "rvdir": "older", "rvprop": "ids|timestamp", "format": "json",
             "formatversion": 2})
    rev = j["query"]["pages"][0]["revisions"][0]
    p = get({"action": "parse", "oldid": rev["revid"], "prop": "text", "format": "json",
             "formatversion": 2})
    return rev["revid"], rev["timestamp"], clean_html(p["parse"]["text"])


def done(doc_id):
    return (RAW / f"{doc_id}.json").exists()


def save(doc):
    (RAW / f"{doc['doc_id']}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{doc['doc_id']:42s} {doc['revision_ts'][:10]} {len(doc['text']):6d} chars")


def main():
    for t in CURRENT:
        if done(slug(t)):
            continue
        title, revid, ts, text = fetch_current(t)
        save({"doc_id": slug(title), "title": title, "kind": "current", "revision_ts": ts,
              "url": f"https://en.wikipedia.org/w/index.php?title={title.replace(' ', '_')}&oldid={revid}",
              "text": text[:MAX_CHARS]})
    for t, ts0 in ARCHIVED:
        if done(f"{slug(t)}_{ts0[:4]}"):
            continue
        revid, ts, text = fetch_archived(t, ts0)
        save({"doc_id": f"{slug(t)}_{ts[:4]}", "title": f"{t} (archived {ts[:4]})", "kind": "archived",
              "revision_ts": ts,
              "url": f"https://en.wikipedia.org/w/index.php?title={t.replace(' ', '_')}&oldid={revid}",
              "text": text[:MAX_CHARS]})


if __name__ == "__main__":
    main()
