"""nrag.retrieve: BM25 index searched with to_query, no model."""

from __future__ import annotations

import math
from collections import Counter

import pytest

from nrag import retrieve as R
from nrag.retrieve import Index

# Snowball English 3.2.1 (what the vendored file is); checked against the package on 108k
# corpus words in scratch/exp/lex/t7_stemcheck.py
STEMS = {
    "caresses": "caress",
    "ponies": "poni",
    "running": "run",
    "generously": "generous",
    "communication": "communic",
    "generalization": "general",
    "skies": "sky",
    "news": "news",
    "dying": "die",
    "ugly": "ugli",
    "early": "earli",
    "only": "onli",
    "atlas": "atlas",
    "past": "past",
    "pasted": "paste",
    "hopping": "hop",
    "controlled": "control",
    "relational": "relat",
    "conditional": "condit",
    "hesitancy": "hesit",
    "vietnamization": "vietnam",
    "decisiveness": "decis",
    "hopefulness": "hope",
    "sensibility": "sensibl",
    "electricity": "electr",
    "homologous": "homolog",
    "proteins": "protein",
    "diabetes": "diabet",
    "studies": "studi",
}


def test_stemmer_is_snowball_english():
    assert {w: R._stem(w) for w in STEMS} == STEMS


def test_terms_drop_stopwords_and_stem_but_grams_pad_words():
    assert R._terms("The Cats are running") == ["cat", "run"]
    assert R._grams("the cat is ok") == ["#cat", "cat#", "#ok#"]
    assert R._grams("ราคา ok") == ["#ok#"]


def test_thai_without_pythainlp_is_character_bigrams(monkeypatch):
    monkeypatch.setattr(R, "_thai_segmenter", lambda: None)
    assert R._terms("ราคา API") == ["รา", "าค", "คา", "api"]
    assert R._terms("ก") == ["ก"]


def test_thai_with_pythainlp_adds_dictionary_words():
    pytest.importorskip("pythainlp")
    toks = R._terms("บัตรเครดิต")
    assert "บัตร" in toks and "เครดิต" in toks and "บั" in toks


DOCS = [
    "the cat sat on the mat",
    "a dog sat on a log",
    "cats and dogs and cats",
    "mat mat mat weaving",
    "",
    "stock markets fell sharply",
]


def test_bm25_matches_the_formula():
    ix = Index()
    ix.add(DOCS, list(range(len(DOCS))))
    f = ix._words
    toks = [R._terms(d) for d in DOCS]
    avgdl = sum(map(len, toks)) / len(toks)
    q = f.query("cat mat")
    got, hit = f.bm25(q)
    for d, t in enumerate(toks):
        want = 0.0
        for term in ("cat", "mat"):
            tf = Counter(t)[term]
            df = sum(term in x for x in toks)
            idf = math.log1p((len(toks) - df + 0.5) / (df + 0.5))
            want += idf * tf * (R.K1 + 1) / (tf + R.K1 * (1 - R.B + R.B * len(t) / avgdl))
        assert got[d] == pytest.approx(want)
    assert hit == {0, 2, 3}


def test_search_ranks_ids_best_first_and_stops_at_k():
    ix = Index()
    ix.add(DOCS, ["a", "b", "c", "d", "e", "f"])
    hits = ix.search("Hey, where did the cat sit?", k=2)
    assert [i for i, _ in hits] == ["c", "a"]  # "cats" twice beats "cat" once
    assert hits[0][1] > hits[1][1]
    assert ix.search("cat", k=0) == []


def test_nothing_to_find_gives_nothing():
    assert Index().search("cat") == []
    ix = Index()
    ix.add(DOCS, list(range(len(DOCS))))
    assert ix.search("") == []
    assert ix.search("zzzz qqqq") == []


def test_character_grams_survive_a_typo():
    ix = Index()
    ix.add(["training plan for a marathon", "stock markets fell"], [1, 2])
    assert ix.search("marathn training")[0][0] == 1
    assert ix.search("marathn")[0][0] == 1  # no word matches; the 4-grams still do


def test_history_reaches_to_query():
    ix = Index()
    ix.add(["solar panels cost about 300 dollars each", "a dog sat on a log"], ["solar", "dog"])
    assert ix.search("how much does it cost?") == ix.search("cost")
    hits = ix.search("how much does it cost?", history=["Tell me about solar panels"])
    assert hits[0][0] == "solar"


def test_add_after_search_updates_the_statistics():
    ix = Index()
    ix.add(["the cat sat"], ["a"])
    assert [i for i, _ in ix.search("dog")] == []
    ix.add(["the dog barked", "a dog and a cat"], ["b", "c"])
    assert len(ix) == 3
    assert {i for i, _ in ix.search("dog")} == {"b", "c"}


def test_bad_input_adds_nothing():
    ix = Index()
    with pytest.raises(ValueError):
        ix.add(["a", "b"], ["x"])
    with pytest.raises(TypeError):
        ix.add(["fine", None], ["x", "y"])  # type: ignore[list-item]
    assert len(ix) == 0
    with pytest.raises(TypeError):
        ix.search(None)  # type: ignore[arg-type]


def test_documents_go_through_to_document():
    ix = Index()
    ix.add(["ｆｕｌｌｗｉｄｔｈ text"], ["x"])  # NFKC on the doc side, as on the query side
    assert ix.search("fullwidth")[0][0] == "x"


def test_thai_query_uses_the_title_boost(monkeypatch):
    monkeypatch.setattr(R, "_thai_segmenter", lambda: None)
    ix = Index()
    ix.add(["ค่าธรรมเนียมรายปี", "ค่าธรรมเนียมรายปี"], ["body", "title"], titles=["", "ค่าธรรมเนียม"])
    hits = ix.search("ค่าธรรมเนียม")
    assert [i for i, _ in hits] == ["title", "body"]
