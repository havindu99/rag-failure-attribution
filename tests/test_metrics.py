import math, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rageval import metrics as M
from rageval.corpus import Document, chunk_document
from rageval.evaluate import attribute
from rageval.qa import Question


def test_precision_recall_basic():
    r, rel = ["a", "b", "c", "d"], {"b", "d", "z"}
    assert M.precision_at_k(r, rel, 4) == 0.5
    assert M.precision_at_k(r, rel, 1) == 0.0
    assert math.isclose(M.recall_at_k(r, rel, 4), 2 / 3)
    assert M.recall_at_k(r, rel, 1) == 0.0
    assert math.isnan(M.recall_at_k(r, set(), 3))


def test_mrr_and_hit():
    assert M.reciprocal_rank(["x", "y", "g"], {"g"}) == 1 / 3
    assert M.reciprocal_rank(["x", "y"], {"g"}) == 0.0
    assert M.hit_at_k(["x", "g"], {"g"}, 1) == 0.0 and M.hit_at_k(["x", "g"], {"g"}, 2) == 1.0


def test_ndcg_perfect_and_worst():
    assert math.isclose(M.ndcg_at_k(["a", "b"], {"a", "b"}, 2), 1.0)
    assert M.ndcg_at_k(["x", "y"], {"a"}, 2) == 0.0


def test_doc_level_dedupes():
    d = M.doc_level(["d1", "d1", "d2"], {"d2"}, 3)
    assert d["doc_mrr"] == 0.5 and d["doc_recall"] == 1.0


def test_normalize_and_key_match():
    assert M.contains_any("It has 1,737.4 km radius [1].", ["1737.4"])
    assert M.key_match("Armstrong and Aldrin", [["armstrong"], ["collins"], ["aldrin"]]) == 2 / 3
    assert not M.contains_any("The year 2012x", ["2012"])


def test_token_f1():
    assert M.token_f1("the cat sat", "the cat sat") == 1.0
    assert M.token_f1("dog", "cat") == 0.0


def test_chunker_covers_text_and_overlaps():
    txt = "\n".join(f"Sentence number {i} is here. It talks about topic {i}." for i in range(60))
    d = Document("d", "T", "u", "2020-01-01T00:00:00Z", "current", txt)
    ch = chunk_document(d, size=300, overlap=80)
    assert ch[0].start == 0 and ch[-1].end >= len(txt) - 5
    assert all(len(c.text) <= 360 for c in ch)
    assert all(ch[i + 1].start < ch[i].end for i in range(len(ch) - 1))   # overlap


def test_attribution_logic():
    q = Question("x", "answerable", "?", "a")
    assert attribute(q, True, True, "full") == "ok"
    assert attribute(q, False, True, "miss") == "retrieval"
    assert attribute(q, False, False, "miss") == "both"
    assert attribute(q, False, False, "full") == "generation"
    assert attribute(q, False, True, "full") == "generation_noise"
    u = Question("u", "unanswerable", "?", "")
    assert attribute(u, False, False, "n/a", empty_abstains=True) == "retrieval_induced"
    assert attribute(u, False, False, "n/a", empty_abstains=False) == "generation"


def test_abstention_detector_handles_adverbs():
    from rageval.generators import is_abstention
    assert is_abstention("The cost is not explicitly stated in the provided passages. [1]")
    assert is_abstention("The flight director was not explicitly mentioned in the context.")
    assert is_abstention("INSUFFICIENT_INFORMATION")
    assert not is_abstention("Saturn has 293 known moons.")


def test_entity_grounding():
    from rageval.evaluate import _entities_grounded
    ctx = ["Halley's Comet. Next perihelion: 28 July 2061. Last perihelion: 8 February 1986."]
    assert _entities_grounded("The comet last reached perihelion on 8 February 1986.", ctx)
    assert not _entities_grounded("Hale-Bopp next reaches perihelion on 28 July 2061.", ctx)
    assert not _entities_grounded("The comet reaches perihelion in 2099.", ctx)


def test_entity_grounding_tolerates_possessive_currency_and_conversions():
    from rageval.evaluate import _entities_grounded
    ctx = ["Hubble Space Telescope. Hubble features a 2.4 m (7 ft 10 in) mirror. Cost per launch: US$450 million (2011)"]
    assert _entities_grounded("Hubble's main mirror is 2.4 meters (7.9 feet).", ctx)
    assert _entities_grounded("The cost per launch was US$450 million (2011).", ctx)
    assert not _entities_grounded("The mirror is 2.4 meters and weighs 9,000 kg.", ctx)
